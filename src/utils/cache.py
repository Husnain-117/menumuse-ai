import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


def build_cache_key(dish_name: str, style_prompt: str, description: str, settings: Dict[str, Any]) -> str:
    """Build a deterministic cache key for an image generation request."""
    payload = {
        "dish": dish_name,
        "style_prompt": style_prompt,
        "description": description,
        "settings": settings,
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached_image(cache_dir: str, key: str) -> Optional[str]:
    """Return path to cached image for this key if it exists, else None."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    candidate = cache_path / f"{key}.png"
    if candidate.exists():
        return str(candidate)
    return None


def save_cached_image(cache_dir: str, key: str, image_path: str) -> str:
    """Persist image under its cache key (copy/rename into cache directory)."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    target = cache_path / f"{key}.png"
    # If image already at target, just return
    if os.path.abspath(image_path) == str(target):
        return str(target)

    # Copy file contents
    with open(image_path, "rb") as src, open(target, "wb") as dst:
        dst.write(src.read())

    return str(target)
