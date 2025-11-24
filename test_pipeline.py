from src.style_analyzer import StyleAnalyzer
from src.description_generator import DescriptionGenerator
from src.image_generator import ImageGenerator
from src.consistency_checker import ConsistencyChecker
import os


def test_complete_pipeline():
    """Test the entire pipeline with sample data"""

    print("=" * 50)
    print("MENUMUSE AI - PIPELINE TEST")
    print("=" * 50)

    # Sample dishes
    dishes = [
        "Margherita Pizza",
        "Caesar Salad",
        "Tiramisu"
    ]

    # Initialize components
    print("\n[1/5] Initializing components...")
    style_analyzer = StyleAnalyzer()
    desc_generator = DescriptionGenerator()
    image_generator = ImageGenerator()
    consistency_checker = ConsistencyChecker()

    # You need to manually place 2-3 reference images in data/reference_images/
    print("\n[2/5] Analyzing reference style...")
    ref_images = [
        "data/reference_images/ref_0.jpg",
        "data/reference_images/ref_1.jpg"
    ]

    # Check if reference images exist
    if not all(os.path.exists(img) for img in ref_images):
        print("ERROR: Please add reference images to data/reference_images/")
        print("Download 2-3 food photos from Unsplash and save them as:")
        print("  - data/reference_images/ref_0.jpg")
        print("  - data/reference_images/ref_1.jpg")
        return

    style_features = style_analyzer.extract_style_features(ref_images)
    style_prompt = style_analyzer.build_style_prompt(style_features)
    print(f"Style Prompt: {style_prompt}")

    print("\n[3/5] Generating descriptions...")
    descriptions = desc_generator.generate_batch_descriptions(dishes, style_prompt)
    for dish, desc in descriptions.items():
        print(f"  {dish}: {desc[:80]}...")

    print("\n[4/5] Generating images (this will take 5-10 minutes)...")
    output_dir = "data/generated_images/test_run"
    generated = image_generator.generate_batch_images(descriptions, style_prompt, output_dir)

    print("\n[5/5] Checking consistency...")
    scores = consistency_checker.check_consistency(ref_images, generated)

    print("\n" + "=" * 50)
    print("TEST COMPLETE!")
    print("=" * 50)
    print(f"Generated images saved to: {output_dir}")

    # Handle case where no scores are available (e.g., image generation failed)
    if scores:
        avg_score = sum(s['score'] for s in scores.values()) / len(scores)
        print(f"Average consistency score: {avg_score:.3f}")

        passing = sum(1 for s in scores.values() if s['consistent'])
        print(f"Passing images: {passing}/{len(scores)}")
    else:
        print("No consistency scores available (no images were successfully generated).")


if __name__ == "__main__":
    test_complete_pipeline()
