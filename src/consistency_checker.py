import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
from config import Config
import os


class ConsistencyChecker:
    def __init__(self):
        """Initialize CLIP model for consistency checking"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(Config.CLIP_MODEL).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(Config.CLIP_MODEL)
        self.model.eval()

    def compute_similarity(self, image1_path, image2_path):
        """
        Compute CLIP similarity between two images

        Args:
            image1_path: Path to first image
            image2_path: Path to second image

        Returns:
            float: Similarity score (0-1)
        """
        image1 = Image.open(image1_path).convert('RGB')
        image2 = Image.open(image2_path).convert('RGB')

        inputs = self.processor(images=[image1, image2], return_tensors="pt").to(self.device)

        with torch.no_grad():
            features = self.model.get_image_features(**inputs)

        # Normalize features
        features = features / features.norm(dim=-1, keepdim=True)

        # Compute cosine similarity
        similarity = (features[0] @ features[1].T).item()

        return similarity

    def check_consistency(self, reference_images, generated_images):
        """
        Check if generated images are consistent with reference style

        Args:
            reference_images: List of reference image paths
            generated_images: Dict of {dish_name: image_path}

        Returns:
            dict: Consistency scores for each generated image
        """
        scores = {}

        for dish_name, gen_image in generated_images.items():
            # Skip if generation failed or file is missing
            if not gen_image or not os.path.exists(gen_image):
                print(f"Skipping consistency check for {dish_name}: no generated image")
                continue

            similarities = []

            for ref_image in reference_images:
                sim = self.compute_similarity(ref_image, gen_image)
                similarities.append(sim)

            # Average similarity with all reference images
            avg_score = np.mean(similarities)
            scores[dish_name] = {
                'score': avg_score,
                'consistent': avg_score >= Config.CONSISTENCY_THRESHOLD
            }

            print(f"{dish_name}: Consistency score = {avg_score:.3f} ({'PASS' if avg_score >= Config.CONSISTENCY_THRESHOLD else 'FAIL'})")

        return scores


# Test the checker
if __name__ == "__main__":
    checker = ConsistencyChecker()
    print("Consistency Checker initialized successfully!")

