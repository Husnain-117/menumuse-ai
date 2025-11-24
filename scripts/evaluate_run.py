import json
import os
import time
from datetime import datetime
from typing import Dict

from config import Config
from src.consistency_checker import ConsistencyChecker


def load_reference_images() -> list:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    refs = []
    if not os.path.isdir(Config.REFERENCE_IMAGES_PATH):
        return refs

    for name in os.listdir(Config.REFERENCE_IMAGES_PATH):
        lower = name.lower()
        if any(lower.endswith(ext) for ext in exts) and name.startswith("ref_"):
            refs.append(os.path.join(Config.REFERENCE_IMAGES_PATH, name))
    return sorted(refs)


def load_generated_images() -> Dict[str, str]:
    exts = {".png"}
    images = {}
    if not os.path.isdir(Config.GENERATED_IMAGES_PATH):
        return images

    for name in os.listdir(Config.GENERATED_IMAGES_PATH):
        lower = name.lower()
        if any(lower.endswith(ext) for ext in exts):
            dish = os.path.splitext(name)[0].replace("_", " ").title()
            images[dish] = os.path.join(Config.GENERATED_IMAGES_PATH, name)
    return images


def main() -> None:
    print("=" * 50)
    print("MENUMUSE AI - EVALUATION")
    print("=" * 50)

    ref_images = load_reference_images()
    gen_images = load_generated_images()

    if not ref_images:
        print("No reference images found in:", Config.REFERENCE_IMAGES_PATH)
        return

    if not gen_images:
        print("No generated images found in:", Config.GENERATED_IMAGES_PATH)
        return

    print(f"Reference images ({len(ref_images)}):")
    for p in ref_images:
        print("  -", os.path.basename(p))

    print(f"Generated images ({len(gen_images)}):")
    for dish, p in gen_images.items():
        print(f"  - {dish}: {os.path.basename(p)}")

    checker = ConsistencyChecker()

    start = time.time()
    scores = checker.check_consistency(ref_images, gen_images)
    end = time.time()

    if not scores:
        print("No scores computed (images may be missing or invalid).")
        return

    avg_score = sum(s["score"] for s in scores.values()) / len(scores)
    passing = sum(1 for s in scores.values() if s["consistent"])

    print("\n" + "-" * 50)
    print("EVALUATION SUMMARY")
    print("-" * 50)
    print(f"Average consistency score: {avg_score:.3f}")
    print(f"Passing images: {passing}/{len(scores)}")
    print(f"Evaluation time (CLIP only): {end - start:.2f} seconds")

    report = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "reference_images": ref_images,
        "generated_images": gen_images,
        "scores": scores,
        "average_score": avg_score,
        "passing": passing,
        "total": len(scores),
        "elapsed_seconds": end - start,
    }

    os.makedirs("reports", exist_ok=True)
    out_path = os.path.join("reports", "evaluation_latest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=float)

    print(f"\nSaved evaluation report to: {out_path}")


if __name__ == "__main__":
    main()
