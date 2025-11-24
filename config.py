import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # Local text model for description generation (no API keys required)
    LOCAL_TEXT_MODEL = "distilgpt2"

    # Model Settings
    # Local Stable Diffusion model ID for diffusers
    LOCAL_SD_MODEL = "runwayml/stable-diffusion-v1-5"
    SDXL_MODEL_VERSION = "stability-ai/sdxl:39ed52f2a78e934b3ba6e2a89f5b1c712de7dfea535525255b1aa35c5565e08b"
    CLIP_MODEL = "openai/clip-vit-base-patch32"

    # Generation Settings (tuned for RTX 4050 VRAM and speed)
    IMAGE_WIDTH = 384
    IMAGE_HEIGHT = 384
    NUM_INFERENCE_STEPS = 20
    CONSISTENCY_THRESHOLD = 0.75

    # Optional adapters (initially off)
    USE_LORA = True
    LORA_PATH = "models/lora/foodstyle_lora.safetensors"

    USE_IP_ADAPTER = False
    IP_ADAPTER_REPO = "h94/IP-Adapter"
    IP_ADAPTER_SUBFOLDER = "models"
    IP_ADAPTER_WEIGHT = "ip-adapter_sd15.bin"

    # Paths
    REFERENCE_IMAGES_PATH = "data/reference_images"
    GENERATED_IMAGES_PATH = "data/generated_images"

    # Flask Settings
    SECRET_KEY = os.urandom(24)
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

