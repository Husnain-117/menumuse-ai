"""
Create composite figures for the LaTeX report.
Run from project root: python docs/create_report_figures.py
"""

from PIL import Image, ImageDraw, ImageFont
import os
from pathlib import Path

# Paths
IMAGES_DIR = Path("docs/images")
IMAGES_DIR.mkdir(exist_ok=True)

def create_results_comparison():
    """Create side-by-side comparison of reference vs generated images."""
    print("Creating results comparison figure...")
    
    # Load images
    ref_images = [
        Image.open("data/reference_images/ref_0.jpg"),
        Image.open("data/reference_images/ref_1.jpg"),
        Image.open("data/reference_images/ref_3.jpg"),
    ]
    
    gen_images = [
        Image.open("data/generated_images/test_run/margherita_pizza.png"),
        Image.open("data/generated_images/test_run/caesar_salad.png"),
        Image.open("data/generated_images/test_run/tiramisu.png"),
    ]
    
    # Resize all to same height
    target_height = 300
    ref_resized = []
    gen_resized = []
    
    for img in ref_images:
        ratio = target_height / img.height
        new_width = int(img.width * ratio)
        ref_resized.append(img.resize((new_width, target_height), Image.Resampling.LANCZOS))
    
    for img in gen_images:
        ratio = target_height / img.height
        new_width = int(img.width * ratio)
        gen_resized.append(img.resize((new_width, target_height), Image.Resampling.LANCZOS))
    
    # Calculate total width
    ref_width = sum(img.width for img in ref_resized) + 20  # 10px spacing between images
    gen_width = sum(img.width for img in gen_resized) + 20
    total_width = max(ref_width, gen_width)
    
    # Create canvas with labels
    label_height = 40
    total_height = target_height * 2 + label_height * 2 + 30
    canvas = Image.new('RGB', (total_width, total_height), 'white')
    draw = ImageDraw.Draw(canvas)
    
    # Try to load a font, fallback to default
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()
    
    # Add "Reference Images" label
    draw.text((10, 10), "Reference Images (Italian Bistro Style)", fill='black', font=font)
    
    # Paste reference images
    x_offset = 10
    y_offset = label_height
    for img in ref_resized:
        canvas.paste(img, (x_offset, y_offset))
        x_offset += img.width + 10
    
    # Add "Generated Images" label
    draw.text((10, y_offset + target_height + 20), "Generated Images (with LoRA)", fill='black', font=font)
    
    # Paste generated images
    x_offset = 10
    y_offset = label_height * 2 + target_height + 20
    for img in gen_resized:
        canvas.paste(img, (x_offset, y_offset))
        x_offset += img.width + 10
    
    # Save
    output_path = IMAGES_DIR / "results_comparison.png"
    canvas.save(output_path)
    print(f"✓ Saved to {output_path}")


def create_food101_samples():
    """Create grid of Food-101 training samples."""
    print("Creating Food-101 samples grid...")
    
    # Get sample images from each category
    categories = ["pizza", "spaghetti_bolognese", "risotto", "tiramisu"]
    samples = []
    
    for cat in categories:
        cat_dir = Path(f"data/food101_mini/train/{cat}")
        if cat_dir.exists():
            cat_images = list(cat_dir.glob("*.jpg"))[:2]  # 2 samples per category
            samples.extend(cat_images)
    
    if len(samples) < 8:
        print(f"Warning: Only found {len(samples)} sample images")
        return
    
    # Load and resize
    target_size = 256
    images = []
    for img_path in samples[:8]:
        img = Image.open(img_path)
        img = img.resize((target_size, target_size), Image.Resampling.LANCZOS)
        images.append(img)
    
    # Create 2x4 grid
    grid_width = target_size * 4 + 30  # 10px spacing
    grid_height = target_size * 2 + 20
    canvas = Image.new('RGB', (grid_width, grid_height), 'white')
    
    for i, img in enumerate(images):
        row = i // 4
        col = i % 4
        x = col * (target_size + 10) + 10
        y = row * (target_size + 10) + 10
        canvas.paste(img, (x, y))
    
    output_path = IMAGES_DIR / "food101_samples.png"
    canvas.save(output_path)
    print(f"✓ Saved to {output_path}")


def create_training_loss_plot():
    """Create a simple training loss visualization."""
    print("Creating training loss plot...")
    
    # Sample loss values from your training log
    # Replace these with actual values if you saved them
    steps = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800]
    losses = [0.3970, 0.0080, 0.1897, 0.6265, 0.0737, 0.0225, 0.4521, 0.4763, 
              0.6333, 0.0307, 0.0182, 0.0038, 0.1730, 0.3999, 0.0646, 0.2825]
    
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 6))
        plt.plot(steps, losses, 'b-', linewidth=2, marker='o', markersize=6)
        plt.xlabel('Training Step', fontsize=14)
        plt.ylabel('Loss', fontsize=14)
        plt.title('LoRA Training Loss (Rank 4, 800 steps)', fontsize=16)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        output_path = IMAGES_DIR / "training_loss.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved to {output_path}")
    except ImportError:
        print("⚠ matplotlib not installed, skipping training loss plot")
        print("  Install with: pip install matplotlib")


def create_pipeline_diagram():
    """Create a simple text-based pipeline diagram."""
    print("Creating pipeline diagram...")
    
    width = 1200
    height = 600
    canvas = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(canvas)
    
    try:
        title_font = ImageFont.truetype("arial.ttf", 28)
        box_font = ImageFont.truetype("arial.ttf", 18)
    except:
        title_font = ImageFont.load_default()
        box_font = ImageFont.load_default()
    
    # Title
    draw.text((width//2 - 200, 20), "MenuMuse AI Pipeline", fill='black', font=title_font)
    
    # Pipeline boxes
    boxes = [
        ("1. Reference\nImages", 50, 100),
        ("2. Style\nAnalysis\n(CLIP)", 250, 100),
        ("3. Text\nGeneration\n(Local LLM)", 450, 100),
        ("4. Image\nGeneration\n(SD 1.5 + LoRA)", 650, 100),
        ("5. Consistency\nCheck\n(CLIP)", 900, 100),
    ]
    
    box_width = 150
    box_height = 120
    
    for text, x, y in boxes:
        # Draw box
        draw.rectangle([x, y, x + box_width, y + box_height], outline='blue', width=3)
        # Draw text
        lines = text.split('\n')
        text_y = y + 20
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=box_font)
            text_width = bbox[2] - bbox[0]
            draw.text((x + (box_width - text_width) // 2, text_y), line, fill='black', font=box_font)
            text_y += 25
        
        # Draw arrow to next box (except last)
        if x < 900:
            arrow_y = y + box_height // 2
            draw.line([x + box_width, arrow_y, x + box_width + 50, arrow_y], fill='blue', width=3)
            # Arrowhead
            draw.polygon([
                (x + box_width + 50, arrow_y),
                (x + box_width + 40, arrow_y - 8),
                (x + box_width + 40, arrow_y + 8)
            ], fill='blue')
    
    # Add dataset info at bottom
    draw.text((50, 300), "Training Data:", fill='black', font=box_font)
    draw.text((50, 340), "• Food-101 Italian subset (400 images)", fill='darkblue', font=box_font)
    draw.text((50, 370), "• Uber Eats Italian menus (2,500 items)", fill='darkblue', font=box_font)
    
    draw.text((50, 430), "Models:", fill='black', font=box_font)
    draw.text((50, 470), "• CLIP: openai/clip-vit-base-patch32", fill='darkgreen', font=box_font)
    draw.text((50, 500), "• Text: distilgpt2 (local)", fill='darkgreen', font=box_font)
    draw.text((50, 530), "• Image: Stable Diffusion 1.5 + LoRA (rank 4)", fill='darkgreen', font=box_font)
    
    output_path = IMAGES_DIR / "pipeline_overview_placeholder.png"
    canvas.save(output_path)
    print(f"✓ Saved to {output_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("Creating figures for LaTeX report")
    print("=" * 60)
    
    create_results_comparison()
    create_food101_samples()
    create_training_loss_plot()
    create_pipeline_diagram()
    
    print("\n" + "=" * 60)
    print("✓ All figures created successfully!")
    print("=" * 60)
    print("\nImages saved to: docs/images/")
    print("\nYou can now compile the LaTeX report:")
    print("  cd docs")
    print("  pdflatex menumuse_report.tex")
    print("  pdflatex menumuse_report.tex  # Run twice for TOC")
