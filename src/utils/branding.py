from pathlib import Path
from typing import Literal

from PIL import Image


Position = Literal["bottom_right", "bottom_left", "top_right", "top_left"]


def add_logo(base_image_path: str, logo_path: str, position: Position = "bottom_right", scale: float = 0.2, opacity: float = 0.85) -> None:
    """Overlay a logo onto a base image in-place.

    Args:
        base_image_path: Path to the generated image to brand.
        logo_path: Path to the logo image (ideally with transparency).
        position: Corner to place the logo (default: bottom_right).
        scale: Fraction of base image width used for logo width.
        opacity: Alpha multiplier for logo (0.0 - 1.0).
    """

    base_file = Path(base_image_path)
    logo_file = Path(logo_path)

    if not base_file.is_file() or not logo_file.is_file():
        return

    base = Image.open(base_file).convert("RGBA")
    logo = Image.open(logo_file).convert("RGBA")

    # Resize logo relative to base width
    target_width = int(base.width * max(0.0, min(scale, 1.0)))
    if target_width <= 0:
        return

    ratio = target_width / logo.width
    logo = logo.resize((target_width, int(logo.height * ratio)))

    # Adjust opacity
    alpha = logo.split()[3].point(lambda p: int(p * max(0.0, min(opacity, 1.0))))
    logo.putalpha(alpha)

    # Compute placement coordinates
    margin = int(0.03 * base.width)

    if position == "top_left":
        x = margin
        y = margin
    elif position == "top_right":
        x = base.width - logo.width - margin
        y = margin
    elif position == "bottom_left":
        x = margin
        y = base.height - logo.height - margin
    else:  # bottom_right
        x = base.width - logo.width - margin
        y = base.height - logo.height - margin

    base.alpha_composite(logo, dest=(x, y))
    base.convert("RGB").save(base_file)
