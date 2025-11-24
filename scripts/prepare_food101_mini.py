import argparse
import os
import random
import shutil
from pathlib import Path
from typing import List

try:
    from torchvision import datasets as tv_datasets
except Exception:
    tv_datasets = None

try:
    from . import concepts  # when run as module
except Exception:
    # allow running as a script: python scripts/prepare_food101_mini.py
    import importlib
    try:
        concepts = importlib.import_module("scripts.concepts")
    except Exception:
        concepts = None

# Optional Hugging Face datasets support
try:
    import datasets as hf_datasets
except Exception:
    hf_datasets = None

DEFAULT_CLASSES: List[str] = [
    "pizza",
    "hamburger",
    "sushi",
    "spaghetti_bolognese",
    "steak",
    "caesar_salad",
    "waffles",
    "cup_cakes",
]


def ensure_food101(root: Path, chosen_classes: List[str], train_count: int, val_count: int, use_hf: bool) -> Path:
    """Ensure Food-101 images are available locally in root/food-101/images.
    If --use_hf is set (or torchvision missing), use Hugging Face datasets to
    download and materialize only the necessary classes/images.
    Returns the path to the images directory: root / "food-101" / "images".
    """
    images_dir = root / "food-101" / "images"
    if images_dir.exists():
        return images_dir

    # Prefer HF if requested or torchvision is unavailable
    if use_hf or tv_datasets is None:
        if hf_datasets is None:
            raise RuntimeError("Hugging Face 'datasets' not available. Install with: pip install datasets")

        print("Downloading Food-101 via Hugging Face datasets (this may take a while)...")
        try:
            ds = hf_datasets.load_dataset("ethz/food101")
        except Exception:
            ds = hf_datasets.load_dataset("food101")

        names = ds["train"].features["label"].names
        # Validate chosen classes against HF names
        missing = [c for c in chosen_classes if c not in names]
        if missing:
            raise SystemExit(f"Classes not found in HF Food-101: {missing}\nAvailable example: {names[:15]} ...")

        images_dir.mkdir(parents=True, exist_ok=True)
        needed = max(train_count + val_count, 60)
        counts = {c: 0 for c in chosen_classes}

        def maybe_save(example, split_name: str):
            label_idx = example["label"]
            cls = names[label_idx]
            if cls not in counts:
                return
            if counts[cls] >= needed:
                return
            img = example["image"]  # PIL.Image
            cls_dir = images_dir / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"hf_{split_name}_{counts[cls]:05d}.jpg"
            img.save(cls_dir / out_name)
            counts[cls] += 1

        for split in ["train", "validation"]:
            for ex in ds[split]:
                # Stop early if all classes are satisfied
                if all(v >= needed for v in counts.values()):
                    break
                maybe_save(ex, split)

        print("Materialized minimal images for classes:")
        for c in chosen_classes:
            print(f"  - {c}: {counts[c]} saved")

        return images_dir

    # Fallback: use torchvision dataset downloader
    print("Downloading Food-101 via torchvision (this may take a while)...")
    _ = tv_datasets.Food101(str(root), download=True)
    if not images_dir.exists():
        raise RuntimeError("Food-101 images not found after download.")
    return images_dir


def list_classes(images_dir: Path):
    return sorted([p.name for p in images_dir.iterdir() if p.is_dir()])


def sample_and_copy(images_dir: Path, out_dir: Path, classes, train_count: int, val_count: int, seed: int):
    rng = random.Random(seed)

    for cls in classes:
        src_cls = images_dir / cls
        if not src_cls.exists():
            raise ValueError(f"Class '{cls}' not found in Food-101 images at {src_cls}")

        files = [p for p in src_cls.glob("*.jpg")]
        if len(files) < (train_count + val_count):
            print(f"Warning: class {cls} has only {len(files)} images; reducing counts.")
        rng.shuffle(files)

        train_files = files[:train_count]
        val_files = files[train_count:train_count + val_count]

        # Create target folders
        tgt_train = out_dir / "train" / cls
        tgt_val = out_dir / "val" / cls
        tgt_train.mkdir(parents=True, exist_ok=True)
        tgt_val.mkdir(parents=True, exist_ok=True)

        for f in train_files:
            shutil.copy2(f, tgt_train / f.name)
        for f in val_files:
            shutil.copy2(f, tgt_val / f.name)

        print(f"Class {cls}: copied {len(train_files)} train, {len(val_files)} val")


def main():
    parser = argparse.ArgumentParser(description="Build a small Food-101 subset for MenuMuse AI")
    parser.add_argument("--root", type=str, default="data", help="Dataset root (will contain food-101/")
    parser.add_argument("--out", type=str, default="data/food101_mini", help="Output subset directory")
    parser.add_argument("--classes", nargs="*", default=None, help="Classes to include (overrides --concept)")
    parser.add_argument("--concept", type=str, default=None, help="Preset concept (e.g., italian_bistro or american_diner)")
    parser.add_argument("--train", type=int, default=40, dest="train_count", help="Train images per class")
    parser.add_argument("--val", type=int, default=10, dest="val_count", help="Val images per class")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--use_hf", action="store_true", help="Use Hugging Face datasets to fetch Food-101")

    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Resolve class list
    if args.classes:
        chosen_classes = args.classes
    elif args.concept and concepts and hasattr(concepts, "CONCEPTS") and args.concept in concepts.CONCEPTS:
        chosen_classes = concepts.CONCEPTS[args.concept]["food101_classes"]
    else:
        chosen_classes = DEFAULT_CLASSES

    images_dir = ensure_food101(root, chosen_classes, args.train_count, args.val_count, args.use_hf)
    available = set(list_classes(images_dir))

    # Validate classes
    missing = [c for c in chosen_classes if c not in available]
    if missing:
        raise SystemExit(f"These classes are not in Food-101: {missing}\nAvailable: {sorted(list(available))[:15]} ...")

    print(f"Preparing subset at: {out}")
    if args.concept:
        print(f"Concept: {args.concept}")
    print(f"Classes: {chosen_classes}")
    print(f"Per-class counts: train={args.train_count}, val={args.val_count}")

    sample_and_copy(images_dir, out, chosen_classes, args.train_count, args.val_count, args.seed)

    print("\nDone. Example folders:")
    for cls in chosen_classes[:3]:
        print(f"  - {out / 'train' / cls}")
        print(f"  - {out / 'val' / cls}")


if __name__ == "__main__":
    main()
