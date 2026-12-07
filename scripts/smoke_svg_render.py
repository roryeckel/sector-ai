"""Render an SVG with the installed package and helpers, without a bot token."""

from PIL import Image

from sector_ai.svg_render import render_svg_png

SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="100" height="40">
  <rect width="100" height="40" fill="#204080"/>
  <text x="20" y="30" fill="white" font-size="28" font-family="Sector AI Missing Smoke Test Font">Hi</text>
</svg>"""


def main():
    with Image.open(render_svg_png(SVG, size=128, transparent=True)) as png:
        assert png.format == "PNG" and png.size == (256, 103)
        assert png.getpixel((5, 5)) == (32, 64, 128, 255)
        assert sum(min(r, g, b, a) > 230 for r, g, b, a in png.get_flattened_data()) > 100
    print("SVG renderer and system font fallback work")


if __name__ == "__main__":
    main()
