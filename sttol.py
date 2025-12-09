import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from diffusers.utils import load_image
from PIL import Image
import cv2
import numpy as np
from google.colab import files
from google.colab import drive
import os

# --- 1. SETUP (GPU CHECK) ---
if not torch.cuda.is_available():
    print("❌ STOP! You are still on CPU. Go to Runtime -> Change Runtime Type -> T4 GPU")
else:
    print("✅ GPU Detected! Loading models...")
    drive.mount('/content/drive')

    # --- 2. LOAD MODELS (Cached in Drive) ---
    model_cache_path = "/content/drive/MyDrive/AI_Models_Cache"

    # We use the 'Scribble' ControlNet which is best for sketches
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-scribble",
        torch_dtype=torch.float16,
        cache_dir=model_cache_path
    )

    # We use Stable Diffusion 1.5 (Standard industry model)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        cache_dir=model_cache_path
    )

    # Use a faster, smarter scheduler (UniPC)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")
    pipe.enable_model_cpu_offload()

    # --- 3. THE PRO GENERATOR ---
    def generate_high_quality():
        print("\n📤 Upload your sketch now!")
        uploaded = files.upload()

        for filename in uploaded.keys():
            image = load_image(filename)
            image = image.resize((512, 512))

            # --- PRO TIP 1: DETAILED PROMPTS ---
            user_input = input("Describe the object (e.g. 'Red Nike sneaker'): ")

            # We automatically add "Magic Words" for realism
            positive_prompt = f"{user_input}, professional product photography, 4k, highly detailed, dramatic lighting, photorealistic, 8k uhd, dslr, soft lighting, high quality"

            # --- PRO TIP 2: NEGATIVE PROMPTS ---
            # This tells the AI what to REMOVE.
            negative_prompt = "lowres, bad anatomy, bad hands, cropped, worst quality, low quality, blurry, cartoon, drawing, sketch, pencil, messy, ugly, grain, noise"

            print("🎨 Generating High-Quality Image...")

            output = pipe(
                positive_prompt,
                negative_prompt=negative_prompt,
                image=image,
                num_inference_steps=50,       # More steps = cleaner image
                controlnet_conditioning_scale=0.9, # 0.9 allows slight creativity to fix bad drawing lines
                guidance_scale=7.5,           # Forces the AI to follow the 'photorealistic' text strictlly
            ).images[0]

            # Show results
            from matplotlib import pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 6))
            ax[0].imshow(image)
            ax[0].set_title("Original Sketch")
            ax[0].axis("off")


            ax[1].imshow(output)
            ax[1].set_title("High-Quality AI Result")
            ax[1].axis("off")
            plt.show()

    generate_high_quality()