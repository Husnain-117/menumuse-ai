import os

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

from config import Config
from src.utils.cache import build_cache_key, get_cached_image, save_cached_image
from src.utils.branding import add_logo
import torch.nn as nn


class ImageGenerator:
    def __init__(self):
        """Initialize local Stable Diffusion pipeline (diffusers)."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        model_spec = getattr(Config, "LOCAL_SD_MODEL", "runwayml/stable-diffusion-v1-5")
        print(f"Loading Stable Diffusion model '{model_spec}' on {self.device}...")

        # Support local single-file checkpoints (no tokens needed)
        if os.path.exists(model_spec) and os.path.isfile(model_spec):
            self.pipe = StableDiffusionPipeline.from_single_file(
                model_spec,
                torch_dtype=dtype,
                safety_checker=None,
            )
        else:
            # Fallback: load by repo ID or local diffusers directory
            self.pipe = StableDiffusionPipeline.from_pretrained(
                model_spec,
                torch_dtype=dtype,
            )

        if self.device == "cuda":
            self.pipe = self.pipe.to("cuda")
            # Enable memory-saving features for GPUs with limited VRAM
            self.pipe.enable_attention_slicing()
            if hasattr(self.pipe, "enable_vae_slicing"):
                self.pipe.enable_vae_slicing()

        # Optionally load LoRA adapter
        try:
            if getattr(Config, "USE_LORA", False) and os.path.exists(getattr(Config, "LORA_PATH", "")):
                print(f"Loading LoRA weights from {Config.LORA_PATH}...")
                try:
                    # Try diffusers-native LoRA format
                    self.pipe.load_lora_weights(Config.LORA_PATH)
                    print("Loaded LoRA via diffusers loader (direct path).")
                except Exception:
                    # Try directory + weight_name pattern
                    try:
                        lora_dir = os.path.dirname(Config.LORA_PATH) or "."
                        weight_name = os.path.basename(Config.LORA_PATH)
                        self.pipe.load_lora_weights(lora_dir, weight_name=weight_name)
                        print("Loaded LoRA via diffusers loader (dir + weight_name).")
                    except Exception:
                        # Fallback to our custom saved LoRA weights
                        print("Falling back to custom LoRA loader...")
                        self._apply_custom_lora(Config.LORA_PATH)
        except Exception as lora_err:
            print(f"Warning: failed to load LoRA weights: {lora_err}")

    def _apply_custom_lora(self, lora_path: str):
        """Apply custom LoRA weights saved by scripts/train_lora_sd15.py.

        The saved state dict contains keys like '<module_name>.lora_down.weight' and
        '<module_name>.lora_up.weight' that correspond to Linear layers in UNet
        attention modules. We reconstruct those adapters and wrap the forward pass.
        """
        try:
            state = torch.load(lora_path, map_location="cpu")
        except Exception as e:
            print(f"Failed to load custom LoRA state: {e}")
            return

        # Group by base module name
        groups = {}
        for k, v in state.items():
            if k.endswith(".lora_down.weight"):
                base = k[:-len(".lora_down.weight")]
                groups.setdefault(base, {})['down'] = v
            elif k.endswith(".lora_up.weight"):
                base = k[:-len(".lora_up.weight")]
                groups.setdefault(base, {})['up'] = v

        # Helper to resolve nested module names, including numeric indices
        def resolve(root, name: str):
            cur = root
            for part in name.split('.'):
                if part.isdigit():
                    cur = cur[int(part)]
                else:
                    cur = getattr(cur, part)
            return cur

        applied = 0
        for base, kv in groups.items():
            if 'down' not in kv or 'up' not in kv:
                continue
            try:
                module = resolve(self.pipe.unet, base)
            except Exception:
                # Module path not found; skip
                continue

            if not isinstance(module, nn.Linear):
                # We only patch Linear layers as trained
                continue

            down_w = kv['down']  # shape: (rank, in_features)
            up_w = kv['up']      # shape: (out_features, rank)
            rank = down_w.shape[0]

            lora_down = nn.Linear(module.in_features, rank, bias=False)
            lora_up = nn.Linear(rank, module.out_features, bias=False)
            with torch.no_grad():
                lora_down.weight.copy_(down_w)
                lora_up.weight.copy_(up_w)

            # Attach and wrap forward
            module.lora_down = lora_down.to(self.device)
            module.lora_up = lora_up.to(self.device)

            orig_forward = module.forward

            def make_forward(m, d, u, orig_f):
                def lora_forward(x):
                    base = orig_f(x)
                    return base + u(d(x))
                return lora_forward

            module.forward = make_forward(module, module.lora_down, module.lora_up, orig_forward)
            applied += 1

        print(f"Applied custom LoRA adapters to {applied} Linear layers.")

    def generate_image(self, description, style_prompt="", output_path=None, logo_path=None):
        """
        Generate image using local Stable Diffusion (diffusers)

        Args:
            description: Detailed dish description from GPT-4
            style_prompt: Style prefix from reference images
            output_path: Where to save the image

        Returns:
            str: Path to generated image
        """

        # Combine style and description
        full_prompt = f"{style_prompt}, {description}" if style_prompt else description
        full_prompt += ", professional food photography, appetizing, high quality, detailed"

        # Negative prompt to avoid common AI artifacts
        negative_prompt = (
            "blurry, distorted, artificial, plastic, cartoon, 3d render, "
            "drawing, ugly, deformed, melted"
        )

        print(f"Generating image with prompt: {full_prompt[:100]}...")

        try:
            kwargs = {
                "prompt": full_prompt,
                "negative_prompt": negative_prompt,
                "num_inference_steps": Config.NUM_INFERENCE_STEPS,
                "guidance_scale": 7.5,
            }

            # Width/height are optional for some pipelines; use if configured
            if getattr(Config, "IMAGE_WIDTH", None) and getattr(Config, "IMAGE_HEIGHT", None):
                kwargs["width"] = Config.IMAGE_WIDTH
                kwargs["height"] = Config.IMAGE_HEIGHT

            # Use autocast only on CUDA to save memory
            if self.device == "cuda":
                with torch.autocast("cuda"):
                    result = self.pipe(**kwargs)
            else:
                result = self.pipe(**kwargs)

            image = result.images[0]

            # Save if path provided
            if output_path:
                image.save(output_path)

                # Apply optional logo overlay in-place
                if logo_path:
                    add_logo(output_path, logo_path)

                print(f"Image saved to: {output_path}")
                return output_path

            return image

        except Exception as e:
            print(f"Error generating image: {e}")
            return None

    def generate_batch_images(self, descriptions, style_prompt="", output_dir=None, force_regenerate=False, logo_path=None):
        """Generate multiple images with simple file-based caching and optional branding."""
        results = {}

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # Simple cache directory under generated images
        cache_dir = os.path.join(Config.GENERATED_IMAGES_PATH, "cache")

        # Settings that affect generation; keep in sync with generate_image
        base_settings = {
            "width": Config.IMAGE_WIDTH,
            "height": Config.IMAGE_HEIGHT,
            "num_inference_steps": Config.NUM_INFERENCE_STEPS,
            "guidance_scale": 7.5,
            "scheduler": "DPMSolverMultistep",
            "logo": bool(logo_path),
        }

        for dish_name, description in descriptions.items():
            print(f"\nGenerating image for: {dish_name}")

            # Create safe filename
            safe_name = dish_name.lower().replace(' ', '_').replace('/', '_')
            output_path = os.path.join(output_dir, f"{safe_name}.png") if output_dir else None

            # Build cache key
            cache_key = build_cache_key(dish_name, style_prompt, description, base_settings)

            # Try cache unless forced regenerate
            cached_path = None if force_regenerate else get_cached_image(cache_dir, cache_key)
            if cached_path:
                print(f"Using cached image for {dish_name}: {cached_path}")
                # Optionally copy cached file into requested output_dir
                if output_path and os.path.abspath(cached_path) != os.path.abspath(output_path):
                    with open(cached_path, "rb") as src, open(output_path, "wb") as dst:
                        dst.write(src.read())
                    results[dish_name] = output_path
                else:
                    results[dish_name] = cached_path
                continue

            # No cache hit; generate new image
            image_path = self.generate_image(description, style_prompt, output_path, logo_path=logo_path)
            if image_path:
                save_cached_image(cache_dir, cache_key, image_path)
            results[dish_name] = image_path

        return results


# Test the generator
if __name__ == "__main__":
    generator = ImageGenerator()
    test_image = generator.generate_image(
        "A perfectly grilled burger with melted cheese and fresh lettuce",
        output_path="test_burger.png"
    )
    print(f"Test image generated: {test_image}")

