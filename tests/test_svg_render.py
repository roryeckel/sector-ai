"""Pixel-level coverage for generated photos and stickers."""

from pathlib import Path

import pytest
from PIL import Image, ImageChops

from sector_ai import svg_render
from sector_ai.capabilities import builtin_tools
from sector_ai.svg_render import SvgRendererUnavailable, render_svg_png, validate_svg

_SVG_FIXTURES = Path(__file__).parent / "fixtures" / "svg"

SVG_CASES = {
    "basic_shape": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
        '<rect x="10" y="10" width="50" height="50" fill="red"/></svg>'
    ),
    "text": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100">'
        '<text x="100" y="50" text-anchor="middle" font-size="20">Hi</text></svg>'
    ),
    "transformed_group": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
        '<g transform="translate(10,10)"><rect width="50" height="50" fill="green"/></g></svg>'
    ),
    "gradient": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
        '<defs><linearGradient id="g"><stop offset="0%" stop-color="red"/>'
        '<stop offset="100%" stop-color="blue"/></linearGradient></defs>'
        '<circle cx="50" cy="50" r="40" fill="url(#g)"/></svg>'
    ),
}


@pytest.mark.parametrize("name", SVG_CASES)
def test_render_svg_png(name):
    png = render_svg_png(SVG_CASES[name], size=250)

    assert png.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(png) as image:
        assert image.mode == "RGB"
        assert max(image.size) == 500
        painted = ImageChops.difference(image, Image.new("RGB", image.size, "white"))
        assert painted.getbbox() == (0, 0, *image.size)
        if name == "text":
            assert image.width > image.height
        if name == "gradient":
            assert image.getpixel((image.width // 4, image.height // 2))[0] > 150
            assert image.getpixel((3 * image.width // 4, image.height // 2))[2] > 150


def framed_svg(attributes, artwork):
    return f'<svg xmlns="http://www.w3.org/2000/svg" {attributes}>{artwork}</svg>'


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [(1200, 600, (500, 250)), (400, 1200, (167, 500))],
)
def test_trims_wide_and_tall_artwork_inside_an_oversized_canvas(width, height, expected):
    svg = framed_svg(
        'width="20000" height="10000"',
        f'<rect x="1750" y="3000" width="{width}" height="{height}" fill="red"/>',
    )
    with Image.open(render_svg_png(svg, size=250)) as image:
        assert image.size == pytest.approx(expected, abs=1)
        assert image.getpixel((2, 2)) == (255, 0, 0)
        assert image.getpixel((image.width - 3, image.height - 3)) == (255, 0, 0)


def test_reframes_overflow_on_both_sides_of_a_nonzero_viewbox():
    svg = framed_svg(
        'viewBox="-50 -50 100 100"',
        '<rect x="-150" y="-70" width="150" height="60" fill="red"/>'
        '<rect x="0" y="-70" width="150" height="60" fill="blue"/>',
    )
    with Image.open(render_svg_png(svg, size=250)) as image:
        assert image.size == pytest.approx((500, 100), abs=1)
        assert image.getpixel((2, 50)) == (255, 0, 0)
        assert image.getpixel((497, 50)) == (0, 0, 255)


@pytest.mark.parametrize("overflow", ['overflow="hidden"', 'style="overflow:clip !important"'])
def test_keeps_explicit_root_viewport_clipping(overflow):
    svg = framed_svg(
        f'width="100" height="70" {overflow}',
        '<rect x="-100" width="100" height="40" fill="red"/><rect width="150" height="40" fill="blue"/>',
    )
    with Image.open(render_svg_png(svg, size=250, transparent=True)) as image:
        assert image.size == pytest.approx((500, 200), abs=2)
        assert image.getpixel((2, 100)) == (0, 0, 255, 255)
        assert image.getpixel((497, 100)) == (0, 0, 255, 255)


def test_keeps_slice_viewport_clipping():
    svg = framed_svg(
        'width="100" height="100" viewBox="0 0 200 100" preserveAspectRatio="xMidYMid slice"',
        '<rect width="200" height="100" fill="red"/><rect x="50" width="100" height="100" fill="blue"/>',
    )
    with Image.open(render_svg_png(svg, size=250)) as image:
        assert image.size == (500, 500)
        assert image.getpixel((2, 2)) == (0, 0, 255)
        assert image.getpixel((497, 497)) == (0, 0, 255)


@pytest.mark.parametrize("root_clip", [False, True])
def test_keeps_clip_paths(root_clip):
    clip = 'clip-path="url(#mask)"'
    artwork = '<rect x="-200" y="-100" width="1000" height="300" fill="red"/>'
    svg = framed_svg(
        f'width="100" height="100" {clip if root_clip else ""}',
        '<defs><clipPath id="mask"><rect x="20" y="40" width="50" height="25"/></clipPath></defs>'
        + (artwork if root_clip else f"<g {clip}>{artwork}</g>"),
    )
    with Image.open(render_svg_png(svg, size=250)) as image:
        assert image.size == pytest.approx((500, 250), abs=2)
        assert image.getpixel((2, 2)) == (255, 0, 0)


def test_keeps_round_stroke_caps_when_path_is_fully_outside_canvas():
    svg = framed_svg(
        'width="100" height="100"',
        '<g transform="translate(-180,-170) scale(1.5)">'
        '<line x1="20" y1="20" x2="100" y2="20" stroke="red" stroke-width="20" stroke-linecap="round"/>'
        "</g>",
    )
    with Image.open(render_svg_png(svg, size=250, transparent=True)) as image:
        assert image.size == pytest.approx((500, 100), abs=2)
        assert image.getbbox() == (0, 0, *image.size)
        assert image.getpixel((0, 0))[3] == 0
        assert image.getpixel((5, image.height // 2)) == (255, 0, 0, 255)


def test_white_paint_counts_but_invisible_geometry_does_not():
    svg = framed_svg(
        'width="1000" height="1000"',
        '<rect x="50" y="60" width="60" height="30" fill="white"/>'
        '<rect x="70" y="70" width="20" height="10" fill="red"/>'
        '<rect x="100000" y="100000" width="50000" height="50000" opacity="0"/>',
    )
    with Image.open(render_svg_png(svg, size=250)) as image:
        assert image.size == pytest.approx((500, 250), abs=1)
        assert image.getpixel((2, 2)) == (255, 255, 255)
        assert image.getpixel((250, 125)) == (255, 0, 0)


def test_render_svg_png_rejects_garbage():
    with pytest.raises(ValueError, match="Unable to parse SVG"):
        render_svg_png("not an svg", size=250)


def test_render_svg_png_rejects_blank_art():
    with pytest.raises(ValueError, match="no visible artwork"):
        render_svg_png(framed_svg('width="100" height="100"', '<circle r="10" opacity="0"/>'), size=250)


@pytest.mark.parametrize(
    ("paint", "definitions"),
    [
        ('fill="blue" fill-opacity="0"', ""),
        ('fill="transparent"', ""),
        ('fill="none" stroke="blue" stroke-opacity="0"', ""),
        (
            'fill="url(#clear)"',
            '<defs><linearGradient id="clear"><stop offset="0" stop-opacity="0"/>'
            '<stop offset="1" stop-opacity="0"/></linearGradient></defs>',
        ),
    ],
)
def test_distant_transparent_paint_does_not_expand_the_frame(paint, definitions):
    svg = framed_svg(
        'width="100" height="100"',
        f'{definitions}<rect width="10" height="10" fill="red"/><rect x="99999" width="10" height="10" {paint}/>',
    )
    with Image.open(render_svg_png(svg, size=250, transparent=True)) as png:
        assert png.size == (500, 500)
        assert png.getextrema() == ((255, 255), (0, 0), (0, 0), (255, 255))


def test_visible_stroke_and_filter_are_kept_on_transparent_geometry():
    svg = framed_svg(
        'width="50" height="20"',
        '<defs><filter id="flood"><feFlood flood-color="lime"/></filter></defs>'
        '<rect x="5" y="5" width="10" height="10" fill-opacity="0" stroke="blue" stroke-width="2"/>'
        '<rect x="35" y="5" width="10" height="10" fill="transparent" filter="url(#flood)"/>',
    )
    with Image.open(render_svg_png(svg, size=100, transparent=True)) as png:
        colors = set(png.get_flattened_data())
        assert (0, 0, 255, 255) in colors
        assert (0, 255, 0, 255) in colors


def test_root_selector_preserves_paint_specificity_and_visibility():
    svg = framed_svg(
        'width="100" height="100" data-sector-ai-root="existing"',
        "<style>svg .ordinary { fill: red } :root > rect { fill: blue }"
        ":root .secondary { display: none }"
        "svg .visible { fill: lime }</style>"
        '<rect width="20" height="10" class="ordinary"/>'
        '<rect x="50" width="10" height="10" class="secondary"/>'
        '<rect x="10" width="10" height="10" class="visible"/>',
    )
    with Image.open(render_svg_png(svg, size=100)) as png:
        assert png.size == (200, 100)
        assert png.getpixel((50, 50)) == (0, 0, 255)
        assert png.getpixel((150, 50)) == (0, 255, 0)


def test_frame_keeps_thin_paint_visible_at_requested_resolution():
    svg = framed_svg(
        'width="152" height="5"',
        '<rect width="0.01" height="5" fill="red"/><rect x="150" width="2" height="5" fill="blue"/>',
    )
    with Image.open(render_svg_png(svg, size=2048, transparent=True)) as png:
        assert png.size == (4096, 135)
        r, g, b, a = png.getpixel((0, 50))
        assert (r, g, b) == (255, 0, 0) and a > 0
        assert png.getpixel((4090, 50)) == (0, 0, 255, 255)


def test_render_svg_png_bounds_coordinate_range():
    svg = framed_svg('width="100" height="100"', '<rect x="2000000" width="20" height="20"/>')
    with pytest.raises(ValueError, match="too far outside"):
        render_svg_png(svg, size=250)


def test_render_svg_png_can_preserve_transparency():
    svg = framed_svg('width="500" height="500"', '<circle cx="250" cy="250" r="100" fill="red"/>')
    png = render_svg_png(svg, size=250, transparent=True)

    with Image.open(png) as image:
        assert image.mode == "RGBA"
        assert image.getpixel((0, 0))[3] == 0
        assert image.getpixel((250, 250)) == (255, 0, 0, 255)


@pytest.mark.parametrize("variant", ["glow", "chevron", "flat"])
def test_exit_protocol_logo_renders_the_logged_artwork(variant):
    svg = (_SVG_FIXTURES / f"exit-protocol-{variant}.svg").read_text(encoding="utf-8")
    # Render large enough to catch the pale outer border of the first upload.
    with Image.open(render_svg_png(svg, size=1000)) as large:
        assert large.size == (2000, 2000)
        for edge in ((1000, 0), (1000, 1999), (0, 1000), (1999, 1000)):
            assert max(large.getpixel(edge)) < 80
        with large.resize((512, 512), Image.Resampling.LANCZOS) as image:

            def count(box, predicate):
                with image.crop(box) as section:
                    return sum(map(predicate, section.get_flattened_data()))

            def cyan(pixel):
                r, g, b = pixel
                return r < 130 and g > 120 and b > 150 and b - r > 60

            def white(pixel):
                return min(pixel) > 155

            assert count((170, 108, 342, 194), cyan) > 1200  # emblem
            rings = count((208, 240, 285, 267), cyan)
            assert rings > 200 if variant != "flat" else rings == 0
            assert count((125, 238, 214, 305), white) > 700  # ex
            assert count((278, 238, 397, 305), white) > 1000  # dus


def test_gaussian_blur_preserves_faint_paint_in_a_transparent_sticker():
    svg = framed_svg(
        'viewBox="0 0 300 300"',
        '<defs><filter id="glow" x="-100%" y="-100%" width="300%" height="300%">'
        '<feGaussianBlur stdDeviation="10"/></filter></defs>'
        '<circle cx="-10" cy="10" r="25" fill="magenta" filter="url(#glow)"/>',
    )
    with Image.open(render_svg_png(svg, size=256, transparent=True)) as image:
        assert image.size == pytest.approx((512, 512), abs=2)
        alpha = image.getchannel("A")
        assert alpha.getpixel((image.width // 2, image.height // 2)) > 200
        assert 0 < alpha.getpixel((image.width // 10, image.height // 2)) < 55
        assert alpha.getpixel((0, 0)) == 0


def test_css_rules_keep_the_original_viewport_and_clip_only_when_requested():
    svg = framed_svg(
        'class="crop" width="100" height="70"',
        "<style>:root.crop { overflow: hidden; } .crop > rect { fill: blue; }</style>"
        '<rect x="-10" width="120" height="50%"/>',
    )
    with Image.open(render_svg_png(svg, size=250)) as image:
        assert image.size == pytest.approx((500, 175), abs=1)
        assert image.getpixel((2, 50)) == (0, 0, 255)
        assert image.getpixel((497, 50)) == (0, 0, 255)


def test_art_smaller_than_a_thousandth_of_a_source_pixel_still_scales():
    svg = framed_svg('width="100" height="100"', '<rect width="0.0001" height="0.0001" fill="blue"/>')
    with Image.open(render_svg_png(svg, size=250)) as image:
        assert image.size == (500, 500)
        assert image.getpixel((250, 250)) == (0, 0, 255)


@pytest.mark.parametrize("families", ["Sector AI Absent 55391", "Sector AI Absent 55391, sans-serif"])
def test_missing_font_renders_the_same_glyphs_as_the_default(families):
    art = '<text x="5" y="45" font-size="28" fill="red">Hello</text>'
    source = framed_svg('width="200" height="100"', art)
    request = source.replace("<text ", f'<text font-family="{families}" ')
    with Image.open(render_svg_png(source, 250)) as default, Image.open(render_svg_png(request, 250)) as fallback:
        assert default.size == fallback.size
        assert ImageChops.difference(default, fallback).getbbox() is None


def test_art_without_text_does_not_scan_fonts(monkeypatch):
    def no_font_scan(_):
        pytest.fail("shape-only artwork should not scan fonts")

    monkeypatch.setattr(svg_render, "_installed_fonts", no_font_scan)
    with Image.open(render_svg_png(SVG_CASES["basic_shape"], 250)) as image:
        assert image.getpixel((250, 250)) == (255, 0, 0)


def test_text_without_any_installed_fonts_fails_clearly(monkeypatch):
    monkeypatch.setattr(svg_render, "_installed_fonts", lambda _: {})
    with pytest.raises(SvgRendererUnavailable, match="installed font"):
        render_svg_png(SVG_CASES["text"], 250)


def test_font_inventory_exposes_family_and_style_not_paths(monkeypatch):
    listing = (
        b"C:\\Windows\\Fonts\\arial.ttf: 'Arial (English, United States)', 'Arial (Unknown, Unknown)', 0, Normal, 400, Normal\n"
        b"/fonts/arial-bold.ttf: 'Arial (English, United States)', 0, Normal, 700, Normal\n"
        b"/fonts/rounded.ttf: 'Arial Rounded MT Bold (Unknown, Unknown)', 0, Italic, 700, Condensed\n"
        b"/fonts/fake.ttf: '/private/location (Unknown, Unknown)', 0, Normal, 400, Normal\n"
        b"/fonts/noto.ttf: 'Noto Serif (Unknown, Unknown)', 0, Normal, 400, Normal\n"
    )
    monkeypatch.setattr(svg_render, "_tool", lambda *args: Path("example-usvg"))
    monkeypatch.setattr(svg_render, "_run", lambda *args, **kwargs: listing)
    svg_render._installed_fonts.cache_clear()
    try:
        result = svg_render.search_svg_fonts("ariaL")
        assert result["fonts"] == [
            {"family": "Arial", "styles": ["normal 400", "normal 700"]},
            {"family": "Arial Rounded MT Bold", "styles": ["italic 700 condensed"]},
        ]
        assert result["fallbacks"] == {"sans-serif": "Arial", "serif": "Noto Serif", "monospace": "Arial"}
        assert not result["has_more"]
        assert not svg_render.search_svg_fonts("/fonts")["fonts"]
        assert [font["family"] for font in svg_render.search_svg_fonts("")["fonts"]] == [
            "Arial",
            "Noto Serif",
            "Arial Rounded MT Bold",
        ]
    finally:
        svg_render._installed_fonts.cache_clear()


async def test_native_svg_font_search_is_read_only(make_context, make_settings, make_update, monkeypatch):
    from sector_ai import capabilities

    def search(query, *, usvg_path):
        assert query == "sans"
        assert usvg_path == "custom-usvg"
        return {"status": "success", "fonts": [{"family": "DejaVu Sans", "styles": ["normal 400"]}]}

    context = make_context(settings=make_settings(usvg_path="custom-usvg"))
    update = make_update(text="which fonts are available?")
    monkeypatch.setattr(capabilities, "search_svg_fonts", search)
    tool = next(t for t in builtin_tools(update, context, context.bot_llm) if t.name == "search_svg_fonts")
    assert not tool.marks_side_effects
    result = await tool.invoke({"query": "sans"})
    assert result["fonts"][0]["family"] == "DejaVu Sans"
    assert (await tool.invoke({"query": 12}))["status"] == "error"
    assert context.bot_llm.call_count == 0
    assert not update.message.calls_to("reply_text")


@pytest.mark.parametrize(
    "artwork",
    [
        '<rect fill="&#117;rl(https://example.test/x)" width="10" height="10"/>',
        r'<style>rect { fill: u\72l("https://example.test/x"); }</style>',
        r'<style>@\69mport "https://example.test/x";</style>',
        '<style>@font-face { font-family: z; src: url("#z"); }</style>',
        '<rect xml:base="https://example.test/" width="10" height="10"/>',
    ],
)
def test_svg_validates_decoded_css_and_resource_references(artwork):
    with pytest.raises(ValueError, match="External SVG|External styles"):
        validate_svg(framed_svg("", artwork))
