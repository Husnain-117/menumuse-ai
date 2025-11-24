import argparse
import os
from pathlib import Path
import sys

import torch
from diffusers import StableDiffusionPipeline
from diffusers.models.attention_processor import LoRAAttnProcessor
from diffusers.optimization import get_cosine_schedule_with_warmup
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Ensure project root is importable when running as a script
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import Config


class ImageOnlyDataset(torch.utils.data.Dataset):
    """Simple dataset that loads images from a directory tree.

    Expects structure like: root/class_name/*.jpg. Labels are not used; we
    only care about images for style fine-tuning.
    """

    def __init__(self, root: str, image_size: int = 512):
        tfm = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        self.inner = datasets.ImageFolder(root=root, transform=tfm)

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, idx):
        img, _ = self.inner[idx]
        return img


def iter_all_modules(root: nn.Module):
    """Iteratively traverse modules without Python recursion and avoid cycles."""
    stack = [("", root)]
    visited = set()
    while stack:
        prefix, mod = stack.pop()
        if id(mod) in visited:
            continue
        visited.add(id(mod))
        yield prefix, mod
        # named_children does not recurse; we recurse manually via the stack
        for name, child in mod.named_children():
            child_name = f"{prefix}.{name}" if prefix else name
            stack.append((child_name, child))


def add_lora_to_unet(unet: nn.Module, rank: int = 4):
    """Use diffusers' LoRA attention processors (memory-safe, official API)."""
    attn_procs = {}
    for name in unet.attn_processors.keys():
        if name.startswith("mid_block"):
            hidden_size = unet.config.block_out_channels[-1]
        elif name.startswith("up_blocks"):
            block_id = int(name.split(".")[1])
            hidden_size = unet.config.block_out_channels[-(block_id + 1)]
        elif name.startswith("down_blocks"):
            block_id = int(name.split(".")[1])
            hidden_size = unet.config.block_out_channels[block_id]
        else:
            # Skip unexpected keys
            continue

        # attn1 = self-attn (no cross), attn2 = cross-attn
        cross_dim = unet.config.cross_attention_dim if ("attn2" in name) else None

        # Use positional arg for hidden_size (some versions use pos-only)
        # Older diffusers versions require positional args only
        if cross_dim is None:
            attn_procs[name] = LoRAAttnProcessor(hidden_size, None, rank)
        else:
            attn_procs[name] = LoRAAttnProcessor(hidden_size, cross_dim, rank)

    unet.set_attn_processor(attn_procs)

    # Collect trainable params from LoRA processors
    trainable = []
    for _, module in unet.attn_processors.items():
        if isinstance(module, LoRAAttnProcessor):
            trainable += list(module.parameters())

    # Freeze rest of UNet
    for p in unet.parameters():
        p.requires_grad = False
    for p in trainable:
        p.requires_grad = True

    return trainable


def save_lora_weights(unet: nn.Module, save_path: str):
    """Save LoRA attention processors in diffusers format (compatible with load_lora_weights)."""
    out_dir = os.path.dirname(save_path) or "."
    weight_name = os.path.basename(save_path)
    os.makedirs(out_dir, exist_ok=True)
    try:
        unet.save_attn_procs(out_dir, weight_name=weight_name)
        print(f"Saved LoRA weights to: {save_path}")
    except Exception as e:
        # Fallback: save state_dict per-processor
        state = {k: v.state_dict() for k, v in unet.attn_processors.items() if isinstance(v, LoRAAttnProcessor)}
        torch.save(state, save_path)
        print(f"Saved LoRA weights (fallback) to: {save_path} ({e})")


def train_lora(
    data_root: str,
    output_path: str,
    model_id: str,
    image_size: int = 512,
    batch_size: int = 2,
    lr: float = 1e-4,
    max_steps: int = 1500,
    rank: int = 4,
    grad_accum_steps: int = 1,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Loading base model: {model_id} on {device} ({dtype})")
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe.to(device)
    pipe.enable_attention_slicing()
    # Extra memory savers
    try:
        pipe.enable_vae_slicing()
    except Exception:
        pass
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass
    try:
        pipe.unet.enable_gradient_checkpointing()
    except Exception:
        pass

    unet = pipe.unet
    lora_params = add_lora_to_unet(unet, rank=rank)

    dataset = ImageOnlyDataset(data_root, image_size=image_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    optimizer = torch.optim.AdamW(lora_params, lr=lr)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max_steps // 10,
        num_training_steps=max_steps,
    )

    vae = pipe.vae
    text_encoder = pipe.text_encoder
    noise_scheduler = pipe.scheduler

    step = 0
    pipe.set_progress_bar_config(disable=False)

    while step < max_steps:
        for batch in dataloader:
            step += 1
            if step > max_steps:
                break

            images = batch.to(device=device, dtype=dtype)

            # Encode images to latents
            with torch.no_grad():
                latents = vae.encode(images).latent_dist.sample() * 0.18215

            # Sample noise
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.num_train_timesteps, (latents.size(0),), device=device).long()

            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # Dummy text embedding (we are only learning style, not content)
            with torch.no_grad():
                text_input = pipe.tokenizer(
                    ["a photo of italian restaurant food"] * latents.size(0),
                    padding="max_length",
                    max_length=pipe.tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )
                text_embeddings = text_encoder(text_input.input_ids.to(device))[0]

            # Predict noise
            noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states=text_embeddings).sample

            loss = nn.functional.mse_loss(noise_pred, noise)
            loss.backward()

            if step % grad_accum_steps == 0:
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if step % 50 == 0:
                print(f"Step {step}/{max_steps} - loss: {loss.item():.4f}")

        if step >= max_steps:
            break

    save_lora_weights(unet, output_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a simple LoRA adapter on Food-101 mini subset (Italian bistro)")
    parser.add_argument("--data_root", type=str, default="data/food101_mini/train", help="Root of training images")
    parser.add_argument(
        "--model_id",
        type=str,
        default=Config.LOCAL_SD_MODEL,
        help="Base Stable Diffusion model id or path",
    )
    parser.add_argument("--output", type=str, default=Config.LORA_PATH, help="Path to save LoRA weights (.pt)")
    parser.add_argument("--image_size", type=int, default=Config.IMAGE_WIDTH, help="Training image size")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_steps", type=int, default=1500)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_lora(
        data_root=args.data_root,
        output_path=args.output,
        model_id=args.model_id,
        image_size=args.image_size,
        batch_size=args.batch_size,
        lr=args.lr,
        max_steps=args.max_steps,
        rank=args.rank,
        grad_accum_steps=args.grad_accum,
    )
