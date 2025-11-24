import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
from config import Config


class StyleAnalyzer:
    def __init__(self):
        """Initialize CLIP model for style analysis"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading CLIP model on {self.device}...")

        self.model = CLIPModel.from_pretrained(Config.CLIP_MODEL).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(Config.CLIP_MODEL)
        self.model.eval()

    def extract_style_features(self, image_paths):
        """
        Extract style features from reference images

        Args:
            image_paths: List of paths to reference images

        Returns:
            dict: Style features including embeddings and keywords
        """
        embeddings = []

        for img_path in image_paths:
            image = Image.open(img_path).convert('RGB')

            # Get CLIP image embedding
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)

            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                embeddings.append(image_features.cpu().numpy())

        # Average embeddings across all reference images
        avg_embedding = np.mean(embeddings, axis=0)

        # Extract style keywords using CLIP text comparison
        style_keywords = self._extract_keywords(image_paths[0])

        return {
            'embedding': avg_embedding,
            'keywords': style_keywords,
            'num_references': len(image_paths)
        }

    def _extract_keywords(self, image_path):
        """Extract style-related keywords from image"""
        image = Image.open(image_path).convert('RGB')

        # Predefined style categories
        style_categories = {
            'lighting': ['warm lighting', 'cool lighting', 'natural light', 'dramatic lighting', 'soft lighting'],
            'ambiance': ['rustic', 'modern', 'elegant', 'casual', 'cozy', 'minimalist'],
            'composition': ['close-up', 'overhead view', 'side angle', 'styled plating'],
            'colors': ['vibrant colors', 'muted tones', 'earth tones', 'bright colors']
        }

        selected_keywords = {}

        for category, keywords in style_categories.items():
            # Prepare inputs
            inputs = self.processor(
                text=keywords,
                images=image,
                return_tensors="pt",
                padding=True
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1).cpu().numpy()[0]

            # Select highest probability keyword
            best_idx = np.argmax(probs)
            selected_keywords[category] = keywords[best_idx]

        return selected_keywords

    def build_style_prompt(self, style_features):
        """Convert style features into a prompt prefix"""
        keywords = style_features['keywords']

        prompt_parts = [
            f"{keywords['ambiance']} restaurant setting",
            f"{keywords['lighting']}",
            f"{keywords['composition']}",
            f"{keywords['colors']}"
        ]

        return ", ".join(prompt_parts)


# Test the analyzer
if __name__ == "__main__":
    analyzer = StyleAnalyzer()
    print("Style Analyzer initialized successfully!")

