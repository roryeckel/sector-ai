"""Rasterize generated SVG with resvg, then frame its painted artwork."""

import math
import os
import re
import shutil
import subprocess
import sysconfig
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore
from xml.etree import ElementTree as ET

import cssselect2
import tinycss2
from PIL import Image

_SVG_NS = "http://www.w3.org/2000/svg"
_MAX_COORDINATE = 1_000_000
_NORMALIZED_LIMIT = 8_000_000
_RENDER_SLOTS = BoundedSemaphore(2)
_FONT_PROBE = b'<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>'
_FONT_LANG = re.compile(r" \([^()]*, [^()]*\)$")
_GENERIC_FAMILIES = {
    "sans-serif": ("Arial", "DejaVu Sans", "Liberation Sans", "Noto Sans", "Helvetica", "Helvetica Neue"),
    "serif": ("Times New Roman", "DejaVu Serif", "Liberation Serif", "Noto Serif", "Times"),
    "monospace": ("Consolas", "DejaVu Sans Mono", "Liberation Mono", "Noto Sans Mono", "Menlo", "Courier New"),
}
_Box = tuple[float, float, float, float]  # x, y, width, height
_SvgTools = tuple[Path, Path]  # usvg, resvg


class SvgRendererUnavailable(RuntimeError):
    """The local SVG programs or their fonts are not installed."""


def validate_svg(source: str) -> ET.Element:
    """Parse without allowing the renderer to access external resources."""
    if re.search(r"<!\s*(DOCTYPE|ENTITY)", source, re.IGNORECASE):
        raise ValueError("DOCTYPE and ENTITY declarations are not allowed in SVG.")
    if "@import" in source.lower():
        raise ValueError("External styles (@import) are not allowed in SVG.")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as error:
        raise ValueError("Unable to parse SVG") from error
    if root.tag.split("}")[-1] != "svg":
        raise ValueError("Expected an SVG root element.")
    for element in root.iter():
        if element.tag.split("}")[-1] in {"image", "feImage", "script", "foreignObject"}:
            raise ValueError("Embedded images, scripts and foreign objects are not allowed.")
        for name, value in element.attrib.items():
            if name.split("}")[-1] in {"href", "src"} and not value.startswith("#"):
                raise ValueError("External SVG references are not allowed.")
        if element.attrib.get("{http://www.w3.org/XML/1998/namespace}base"):
            raise ValueError("External SVG base paths are not allowed.")
        if element.tag.split("}")[-1] == "style":
            _check_css("".join(element.itertext()))
        for value in element.attrib.values():
            _check_css(value)
    for reference in re.findall(r"url\s*\((.*?)\)", source, flags=re.IGNORECASE | re.DOTALL):
        if not reference.strip(" \t\r\n'\"").startswith("#"):
            raise ValueError("External SVG URLs are not allowed.")
    return root


def _check_css(text: str) -> None:
    """Check parsed CSS too, so escaped or XML-encoded URLs are still local."""
    if not any(char in text for char in "(\\@"):
        return
    pending = tinycss2.parse_component_value_list(text)
    while pending:
        token = pending.pop()
        if token.type == "at-keyword" and token.lower_value in {"font-face", "import"}:
            raise ValueError("External styles or fonts are not allowed in SVG.")
        if token.type == "url" and not token.value.startswith("#"):
            raise ValueError("External SVG URLs are not allowed.")
        if token.type == "function":
            if token.lower_name == "url":
                args = [arg for arg in token.arguments if arg.type not in {"whitespace", "comment"}]
                if len(args) != 1 or args[0].type != "string" or not args[0].value.startswith("#"):
                    raise ValueError("External SVG URLs are not allowed.")
            pending.extend(token.arguments)
        elif token.type in {"{} block", "() block", "[] block"}:
            pending.extend(token.content)


def _overflow_declarations(css):
    for item in tinycss2.parse_declaration_list(css, skip_comments=True, skip_whitespace=True):
        if item.type == "declaration" and item.lower_name == "overflow":
            value = tinycss2.serialize(item.value).strip().lower()
            if value in {"visible", "hidden", "clip", "scroll", "auto"}:
                yield item.important, value


def _clips_viewport(root: ET.Element) -> bool:
    # usvg resolves SVG layout but doesn't materialize the outer viewport clip.
    # Resolve its overflow before normalizing, including styles on the root.
    matcher = cssselect2.Matcher()
    for style in root.iter(f"{{{_SVG_NS}}}style"):
        for rule in tinycss2.parse_stylesheet(style.text or "", skip_comments=True, skip_whitespace=True):
            if rule.type != "qualified-rule" or not (values := tuple(_overflow_declarations(rule.content))):
                continue
            try:
                for selector in cssselect2.compile_selector_list(rule.prelude):
                    matcher.add_selector(selector, values)
            except cssselect2.SelectorError:
                continue
    element = cssselect2.ElementWrapper.from_xml_root(root)
    candidates = [(False, False, root.get("overflow", "").strip().lower())]
    for _, _, pseudo, values in matcher.match(element):
        if pseudo is None:
            candidates.extend((important, False, value) for important, value in values)
    candidates.extend((important, True, value) for important, value in _overflow_declarations(root.get("style", "")))
    # Matcher returns CSS rules in specificity/source order; last wins a tie.
    overflow = max(reversed(candidates), key=lambda item: item[:2])[2]
    return overflow in {"hidden", "clip", "scroll", "auto"} or (
        overflow != "visible" and root.get("preserveAspectRatio", "").split()[-1:] == ["slice"]
    )


def _replace_root_selector(tokens, marker):
    result = []
    changed = False
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if (
            token == ":"
            and index + 1 < len(tokens)
            and tokens[index + 1].type == "ident"
            and tokens[index + 1].lower_value == "root"
        ):
            result.append(marker)
            changed = True
            index += 2
            continue
        if token.type == "function":
            token.arguments, replaced = _replace_root_selector(token.arguments, marker)
            changed |= replaced
        result.append(token)
        index += 1
    return result, changed


def _usvg_source(source: str, document: ET.Element) -> bytes:
    # usvg 0.49 ignores :root. A private attribute selector matches just the
    # outer SVG with the same specificity, unlike a type or ID selector.
    attribute = "data-sector-ai-root"
    while attribute in source:
        attribute += "_"
    (marker,) = tinycss2.parse_component_value_list(f"[{attribute}]")
    changed = False
    for style in document.iter(f"{{{_SVG_NS}}}style"):
        rules = tinycss2.parse_stylesheet(style.text or "")
        replaced = False
        for rule in rules:
            if rule.type == "qualified-rule":
                rule.prelude, found = _replace_root_selector(rule.prelude, marker)
                replaced |= found
        if replaced:
            style.text = tinycss2.serialize([rule for rule in rules if rule.type != "error"])
            changed = True
    if changed:
        document.set(attribute, "")
        return _serialize(document)
    return source.encode("utf-8")


def _tool(name: str, configured: str = "") -> Path:
    if configured := configured.strip():
        if found := shutil.which(configured):
            return Path(found).resolve()
        raise SvgRendererUnavailable(f"The configured {name} executable was not found.")
    suffix = ".exe" if os.name == "nt" else ""
    local = Path(sysconfig.get_path("scripts")) / f"{name}{suffix}"
    if local.is_file():
        return local
    if found := shutil.which(name):
        return Path(found).resolve()
    raise SvgRendererUnavailable(f"SVG tools are not installed ({name} is missing). Run sector-ai-install-svg-tools.")


def resolve_svg_tools(*, usvg_path: str = "", resvg_path: str = "") -> _SvgTools:
    """Resolve the external helpers before asking a model to generate SVG."""
    return _tool("usvg", usvg_path), _tool("resvg", resvg_path)


def _run(tool: Path, args: list[str], source: bytes, *, error: str) -> bytes:
    try:
        result = subprocess.run(
            [str(tool), *args],
            input=source,
            capture_output=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("SVG rendering exceeded its time limit") from exc
    except OSError as exc:
        raise SvgRendererUnavailable(f"Could not start SVG tool {tool.name}.") from exc
    if result.returncode or not result.stdout:
        raise ValueError(error)
    return result.stdout


def _parse_font_list(data: bytes) -> dict[str, tuple[str, ...]]:
    fonts: dict[str, set[str]] = {}
    for line in data.decode("utf-8", errors="replace").splitlines():
        # Only use the face metadata, never the font file path. The same face
        # can list several names (including aliases in different languages).
        _, separator, face = line.partition(": '")
        fields = face.rsplit(", ", 4)
        if not separator or len(fields) != 5:
            continue
        names, index, style, weight, stretch = fields
        if not index.isdecimal() or not weight.isdecimal() or style not in {"Normal", "Italic", "Oblique"}:
            continue
        if not stretch.isascii() or not stretch.isalpha():
            continue
        label = f"{style.lower()} {weight}" + (f" {stretch.lower()}" if stretch != "Normal" else "")
        for name in names.removesuffix("'").split("', '"):
            family = _FONT_LANG.sub("", name).strip()
            if 0 < len(family) <= 120 and family.isprintable() and not any(c in family for c in "/\\"):
                fonts.setdefault(family, set()).add(label)
    return {name: tuple(sorted(styles)) for name, styles in sorted(fonts.items(), key=lambda item: item[0].casefold())}


@lru_cache(maxsize=8)
def _installed_fonts(usvg: Path) -> dict[str, tuple[str, ...]]:
    try:
        listing = _run(
            usvg, ["--quiet", "--list-fonts", "-", "-c"], _FONT_PROBE, error="No usable SVG fonts were found"
        )
    except ValueError as exc:
        raise SvgRendererUnavailable("The SVG renderer could not find usable system fonts.") from exc
    return _parse_font_list(listing)


def _font_defaults(fonts: dict[str, tuple[str, ...]]) -> dict[str, str]:
    if not fonts:
        raise SvgRendererUnavailable("The SVG renderer needs at least one installed font to draw text.")
    available = {name.casefold(): name for name in fonts}
    defaults = {
        generic: next((available[name.casefold()] for name in preferred if name.casefold() in available), None)
        for generic, preferred in _GENERIC_FAMILIES.items()
    }
    fallback = next((name for name in defaults.values() if name is not None), next(iter(fonts)))
    return {generic: name or fallback for generic, name in defaults.items()}


def search_svg_fonts(query: str, *, usvg_path: str = "") -> dict:
    """Return a bounded list of face names/styles from this renderer's font database."""
    fonts = _installed_fonts(_tool("usvg", usvg_path))
    defaults = _font_defaults(fonts) if fonts else {}
    needle = " ".join(query.casefold().split())
    if needle:
        matches = [family for family in fonts if all(part in family.casefold() for part in needle.split())]
        matches.sort(key=lambda family: (family.casefold() != needle, not family.casefold().startswith(needle)))
    else:
        matches = list(dict.fromkeys([*defaults.values(), *fonts]))
    return {
        "status": "success",
        "fonts": [{"family": family, "styles": list(fonts[family][:12])} for family in matches[:8]],
        "fallbacks": defaults,
        "has_more": len(matches) > 8,
    }


def _serialize(root: ET.Element) -> bytes:
    return ET.tostring(root, encoding="utf-8")


def _remove_invisible_nodes(parent: ET.Element, transparent_paints: set[str]) -> None:
    # usvg expands <use> and normalizes colors, paint servers and numeric
    # opacity. Do not let definitively invisible geometry widen the bbox.
    for child in list(parent):
        kind = child.tag.rsplit("}", 1)[-1]
        if kind in {"g", "path"}:
            if child.get("opacity") == "0" or child.get("visibility") in {"hidden", "collapse"}:
                parent.remove(child)
                continue
            # A filter such as feFlood can paint even with a transparent
            # input, and can depend on the original geometry for its region.
            if "filter" in child.attrib:
                continue
            if kind == "g":
                _remove_invisible_nodes(child, transparent_paints)
            elif all(
                child.get(f"{paint}-opacity") == "0" or child.get(paint, default) in transparent_paints
                for paint, default in (("fill", "#000000"), ("stroke", "none"))
            ):
                parent.remove(child)


def _normalize(usvg: Path, source: str, document: ET.Element) -> ET.Element:
    clip_viewport = _clips_viewport(document)
    options = ["--quiet"]
    if any(element.tag.rsplit("}", 1)[-1] == "text" for element in document.iter()):
        defaults = _font_defaults(_installed_fonts(usvg))
        options.extend(["--font-family", defaults["sans-serif"]])
        for generic, family in defaults.items():
            options.extend([f"--{generic}-family", family])
    else:
        options.append("--skip-system-fonts")
    # Resolve CSS, percentages, viewBox transforms and glyph outlines in the
    # original viewport before changing the frame. Never rewrite stored SVG.
    data = _run(
        usvg,
        [*options, "-", "-c"],
        _usvg_source(source, document),
        error="Unable to parse SVG",
    )
    if len(data) > _NORMALIZED_LIMIT:
        raise ValueError("SVG is too complex to render")
    root = ET.fromstring(data)
    transparent_paints = {"none"}
    for kind in ("linearGradient", "radialGradient"):
        for gradient in root.iter(f"{{{_SVG_NS}}}{kind}"):
            if all(stop.get("stop-opacity") == "0" for stop in gradient):
                transparent_paints.add(f"url(#{gradient.attrib['id']})")
    _remove_invisible_nodes(root, transparent_paints)
    width, height = float(root.attrib["width"]), float(root.attrib["height"])
    if any(not math.isfinite(edge) or not 0 < edge <= 100_000 for edge in (width, height)):
        raise ValueError("Invalid SVG dimensions")
    if clip_viewport:
        ids = {element.get("id") for element in root.iter()}
        clip_id = "sector-ai-viewport"
        while clip_id in ids:
            clip_id += "_"
        clip = ET.Element(f"{{{_SVG_NS}}}clipPath", {"id": clip_id})
        ET.SubElement(clip, f"{{{_SVG_NS}}}rect", {"width": str(width), "height": str(height)})
        group = ET.Element(f"{{{_SVG_NS}}}g", {"clip-path": f"url(#{clip_id})"})
        group.extend(root)
        root[:] = [clip, group]
    return root


def _drawing_bounds(resvg: Path, root: ET.Element) -> _Box:
    # --query-bbox prints only three decimal places. Query in larger units so
    # subpixel artwork remains measurable before we zoom it to the final size.
    factor = 128
    children = list(root)
    group = ET.Element(f"{{{_SVG_NS}}}g", {"transform": f"scale({factor})"})
    group.extend(children)
    root[:] = [group]
    data = _run(resvg, ["--quiet", "--query-bbox", "-"], _serialize(root), error="SVG has no visible artwork")
    root[:] = children
    x, y, width, height = (float(value) / factor for value in data.split(b","))
    coordinates = (x, y, x + width, y + height)
    if any(not math.isfinite(value) or abs(value) > _MAX_COORDINATE for value in coordinates):
        raise ValueError("SVG artwork is too far outside the canvas")
    if width <= 0 or height <= 0:
        raise ValueError("SVG has no visible artwork")
    return x, y, width, height


def _raster(resvg: Path, root: ET.Element, box: _Box, side: int) -> tuple[Image.Image, _Box]:
    x, y, w, h = box
    scale = side / max(w, h)
    width, height = (max(1, min(side, math.ceil(edge * scale - 1e-9))) for edge in (w, h))
    # Set a viewport with the same aspect ratio as the output pixels, padding
    # only the shorter axis by at most one pixel. Never use a non-uniform scale.
    raster_w, raster_h = width / scale, height / scale
    x, y = x - (raster_w - w) / 2, y - (raster_h - h) / 2
    root.attrib.update(
        width=str(width),
        height=str(height),
        viewBox=f"{x} {y} {raster_w} {raster_h}",
        preserveAspectRatio="xMinYMin meet",
    )
    data = _run(resvg, ["--quiet", "-", "-c"], _serialize(root), error="Unable to rasterize SVG")
    with Image.open(BytesIO(data)) as png:
        return png.convert("RGBA"), (x, y, raster_w, raster_h)


def _alpha_bounds(image: Image.Image) -> tuple[int, int, int, int]:
    if not (box := image.getbbox()):
        raise ValueError("SVG has no visible artwork")
    return box


def _frame_artwork(resvg: Path, root: ET.Element, pixels: int) -> Image.Image:
    x, y, w, h = bounds = _drawing_bounds(resvg, root)
    # Look for paint at the final output scale. A smaller probe can miss a
    # thin feature that is visible at this size, then crop it out entirely.
    probe, (px, py, pw, ph) = _raster(resvg, root, bounds, pixels)
    with probe:
        x0, y0, x1, y1 = _alpha_bounds(probe)
        if (x0, y0, x1, y1) == (0, 0, *probe.size):
            return probe.copy()
        # Keep exact vector edges when the probe paints to its boundary. Use
        # probe pixels only to contract conservative filter and mask bounds.
        left = max(x, px + x0 * pw / probe.width) if x0 else x
        top = max(y, py + y0 * ph / probe.height) if y0 else y
        right = min(x + w, px + x1 * pw / probe.width) if x1 < probe.width else x + w
        bottom = min(y + h, py + y1 * ph / probe.height) if y1 < probe.height else y + h
    image, _ = _raster(resvg, root, (left, top, right - left, bottom - top), pixels)
    with image:
        return image.crop(_alpha_bounds(image))


def render_svg_png(svg: str, size: int, *, transparent: bool = False, tools: _SvgTools | None = None) -> BytesIO:
    """Render a PNG with a longest edge of twice the configured base size."""
    if not 1 <= size <= 2048:
        raise ValueError("Invalid SVG output size")
    source = validate_svg(svg)
    usvg, resvg = tools or resolve_svg_tools()
    pixels = 2 * size
    with _RENDER_SLOTS:
        normalized = _normalize(usvg, svg, source)
        image = _frame_artwork(resvg, normalized, pixels)
    width, height = image.size
    if (longest := max(width, height)) != pixels:
        target = tuple(max(1, round(edge * pixels / longest)) for edge in image.size)
        cropped, image = image, image.resize(target, Image.Resampling.LANCZOS)
        cropped.close()
    if not transparent:
        with image:
            white = Image.new("RGB", image.size, "white")
            white.paste(image, mask=image.getchannel("A"))
        image = white
    png = BytesIO()
    with image:
        image.save(png, format="PNG")
    png.seek(0)
    return png
