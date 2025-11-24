import argparse
import json
import re
from pathlib import Path

import pandas as pd
from typing import Dict, Any


# Inline concept presets here so we don't depend on another module
CONCEPTS: Dict[str, Dict[str, Any]] = {
    "american_diner": {
        "food101_classes": [
            "hamburger",
            "hot_dog",
            "club_sandwich",
            "chicken_wings",
        ],
        "keywords_any": [
            "burger", "hot dog", "sandwich", "wings", "bbq", "bacon", "cheddar",
            "american", "grill"
        ],
        "category_substrings": ["American", "Burger", "Sandwich", "Wings", "Hot Dog"],
    },
    "italian_bistro": {
        "food101_classes": [
            "pizza",
            "spaghetti_bolognese",
            "risotto",
            "tiramisu",
        ],
        "keywords_any": [
            "pasta", "garlic", "basil", "tomato", "mozzarella", "risotto",
            "tiramisu", "italian", "pizza"
        ],
        "category_substrings": ["Italian", "Pizza", "Pasta", "Risotto"],
    },
    "japanese_sushi_bar": {
        "food101_classes": [
            "sushi",
            "miso_soup",
            "ramen",
            "tempura",
        ],
        "keywords_any": [
            "sushi", "tuna", "salmon", "nori", "ramen", "tempura", "umami", "miso",
            "wasabi"
        ],
        "category_substrings": ["Japanese", "Sushi", "Ramen", "Tempura"],
    },
}


# Heuristic column options seen in menu CSVs
NAME_COL_CANDIDATES = [
    "item_name",
    "name",
    "title",
    "menu_item",
    "dish",
]
DESC_COL_CANDIDATES = [
    "item_description",
    "description",
    "desc",
    "long_description",
]
CAT_COL_CANDIDATES = [
    "category",
    "categories",
    "menu_category",
    "section",
]


def pick_first_existing(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def contains_any(text: str, needles):
    if not isinstance(text, str):
        return False
    t = text.lower()
    return any(n.lower() in t for n in needles)


def filter_rows(df: pd.DataFrame, keywords_any, category_substrings):
    name_col = pick_first_existing(df, NAME_COL_CANDIDATES)
    desc_col = pick_first_existing(df, DESC_COL_CANDIDATES)
    cat_col = pick_first_existing(df, CAT_COL_CANDIDATES)

    if name_col is None or desc_col is None:
        raise SystemExit(
            f"Could not find dish/description columns in CSV.\n"
            f"Tried name: {NAME_COL_CANDIDATES}\nTried desc: {DESC_COL_CANDIDATES}\nFound columns: {list(df.columns)[:25]}..."
        )

    # Normalize missing category
    if cat_col is None:
        df["__cat_tmp"] = ""
        cat_col = "__cat_tmp"

    mask_keywords = df[name_col].apply(lambda x: contains_any(x, keywords_any)) | \
                    df[desc_col].apply(lambda x: contains_any(x, keywords_any))

    mask_cats = df[cat_col].apply(lambda x: contains_any(x, category_substrings))

    keep = mask_keywords | mask_cats
    filtered = df[keep].copy()
    filtered = filtered[[name_col, desc_col, cat_col]].rename(columns={
        name_col: "dish",
        desc_col: "description",
        cat_col: "category"
    })

    # Basic cleaning
    filtered.dropna(subset=["dish", "description"], inplace=True)
    filtered["dish"] = filtered["dish"].astype(str).str.strip()
    filtered["description"] = filtered["description"].astype(str).str.strip()

    # Remove too-short descriptions
    filtered = filtered[filtered["description"].str.split().str.len() >= 4]

    # Deduplicate by dish+description
    filtered.drop_duplicates(subset=["dish", "description"], inplace=True)

    return filtered


def to_jsonl(df: pd.DataFrame, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            obj = {
                "dish": row["dish"],
                "description": row["description"],
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Filter Uber Eats menus dataset into concept-aligned JSONL for LLM fine-tuning")
    parser.add_argument("--input", required=True, help="Path to Uber Eats CSV (download from Kaggle)")
    parser.add_argument("--out", default="data/text/menus_filtered.jsonl", help="Output JSONL path")
    parser.add_argument("--concept", choices=["american_diner", "italian_bistro", "japanese_sushi_bar"], required=True)
    parser.add_argument("--sample", type=int, default=2000, help="Optional max rows to keep after filtering")

    args = parser.parse_args()

    if args.concept not in CONCEPTS:
        raise SystemExit(f"Unknown concept '{args.concept}'. Available: {list(CONCEPTS.keys())}")

    cfg = CONCEPTS[args.concept]
    keywords = cfg["keywords_any"]
    cat_subs = cfg["category_substrings"]

    df = pd.read_csv(args.input)
    filtered = filter_rows(df, keywords, cat_subs)

    if args.sample and len(filtered) > args.sample:
        filtered = filtered.sample(n=args.sample, random_state=42)

    out_path = Path(args.out)
    to_jsonl(filtered, out_path)

    # Also save a preview CSV for inspection
    preview_csv = out_path.with_suffix(".csv")
    filtered.to_csv(preview_csv, index=False)

    print(f"Saved {len(filtered)} rows to {out_path}")
    print(f"Preview CSV: {preview_csv}")


if __name__ == "__main__":
    main()
