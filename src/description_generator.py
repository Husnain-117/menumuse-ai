import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import Config


class DescriptionGenerator:
    def __init__(self):
        """Initialize a local text-generation model (no API keys)."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_id = getattr(Config, "LOCAL_TEXT_MODEL", "distilgpt2")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.model.to(self.device)

        # Some GPT-2 family models don't have a PAD token
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate_description(self, dish_name, style_context=""):
        """
        Generate an appetizing, visual description entirely locally.

        Args:
            dish_name: e.g., "Margherita Pizza"
            style_context: Optional style text produced by CLIP analysis

        Returns:
            str: A short visual description for image generation
        """

        style_text = style_context if style_context else "professional food photography"
        prompt = (
            "You are a professional food photographer's assistant.\n"
            f"Dish: {dish_name}\n"
            f"Style: {style_text}\n"
            "Provide 2 short sentences that describe only the VISUAL appearance,"
            " focusing on plating, garnish, composition, lighting, and texture.\n"
            "Description:"
        )

        try:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=90,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                repetition_penalty=1.15,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )

            full_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Keep only the part after "Description:" if present
            desc_part = full_text.split("Description:")[-1].strip()

            # Basic cleanup and fallback if the model output is too short
            if len(desc_part.split()) < 8 or len(desc_part) > 500:
                desc_part = (
                    f"{dish_name} plated with styled presentation, {style_text}. "
                    "Emphasize visible ingredients, fresh garnish, appealing texture, and flattering lighting."
                )

            # Ensure it stays roughly 2-3 sentences
            sentences = desc_part.split(".")
            desc_clean = ". ".join([s.strip() for s in sentences if s.strip()][:3]).strip()
            if not desc_clean.endswith("."):
                desc_clean += "."
            return desc_clean

        except Exception as e:
            print(f"Error generating local description: {e}")
            return (
                f"{dish_name} plated neatly with visible key ingredients, {style_text}. "
                "Crisp focus, appetizing lighting, and clean composition."
            )

    def generate_batch_descriptions(self, dish_names, style_context=""):
        """Generate descriptions for multiple dishes locally."""
        descriptions = {}
        for dish_name in dish_names:
            print(f"Generating description for: {dish_name}")
            descriptions[dish_name] = self.generate_description(dish_name, style_context)
        return descriptions

