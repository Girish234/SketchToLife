# SketchToLife

Transform your sketches into photorealistic images using AI-powered image generation.

## Overview

SketchToLife is a powerful tool that converts hand-drawn sketches and rough drawings into high-quality, photorealistic images using Stable Diffusion and ControlNet technology. Simply upload your sketch, describe what you want, and let AI do the rest.

## Features

- **Sketch-to-Image Generation**: Convert sketches into detailed, realistic images
- **Professional Quality Output**: Generates 4K, photorealistic images with advanced prompting
- **ControlNet Integration**: Uses Scribble ControlNet for precise sketch adherence
- **GPU-Optimized**: Fast generation with CUDA support
- **Smart Scheduling**: UniPC multistep scheduler for efficient inference
- **Customizable Prompts**: Create exactly what you envision with detailed descriptions

## Requirements

- Python 3.8+
- NVIDIA GPU with CUDA support (T4 GPU or better recommended)
- Google Colab environment (or local GPU setup with PyTorch)

## Dependencies

```
torch
diffusers
Pillow (PIL)
opencv-python (cv2)
numpy
matplotlib
```

## Installation

### For Google Colab:

1. Open the notebook in Google Colab
2. Run the cells to install dependencies
3. Connect to your Google Drive for model caching
4. Upload your sketch when prompted

### For Local Setup:

```bash
pip install torch diffusers pillow opencv-python numpy matplotlib
```

## Usage

1. **Prepare Your Sketch**: Create or upload a sketch (PNG, JPG format recommended)
2. **Run the Script**: Execute `sttol.py` in Google Colab
3. **Upload Sketch**: Select your sketch file when prompted
4. **Describe Your Vision**: Enter a detailed description (e.g., "Red Nike sneaker, leather material")
5. **Generate**: The AI will create a photorealistic image from your sketch

### Example Prompts:

- "Red Nike sneaker, leather material, professional product photography"
- "Golden retriever dog, fluffy fur, sitting, sunlight, detailed eyes"
- "Vintage wooden chair, carved details, ornate legs, studio lighting"

## How It Works

1. **Sketch Upload**: Your sketch is loaded and resized to 512x512 pixels
2. **ControlNet Processing**: The Scribble ControlNet understands your sketch structure
3. **Text Prompting**: Your description guides the image generation
4. **AI Generation**: Stable Diffusion v1.5 creates a photorealistic image following both the sketch and description
5. **Negative Prompting**: Built-in filters remove unwanted artifacts

## Key Parameters

- **num_inference_steps**: 50 (More steps = cleaner image)
- **controlnet_conditioning_scale**: 0.9 (Allows slight creativity to fix bad drawing lines)
- **guidance_scale**: 7.5 (Forces AI to follow photorealistic text strictly)

## Model Information

- **Base Model**: Stable Diffusion v1.5
- **ControlNet**: Scribble ControlNet (lllyasviel/sd-controlnet-scribble)
- **Scheduler**: UniPC Multistep Scheduler
- **Precision**: float16 (optimized for GPU memory)

## Tips for Best Results

1. **Clear Sketches**: Well-defined sketch lines produce better results
2. **Detailed Descriptions**: Be specific about colors, materials, lighting, and style
3. **Quality Keywords**: Use terms like "professional photography", "4k", "photorealistic"
4. **Avoid Keywords**: The script filters out low-quality indicators automatically
5. **Adjust Parameters**: Experiment with guidance_scale (7-10) for different results

## Troubleshooting

- **GPU Not Detected**: Ensure you're using a GPU runtime in Colab (Runtime → Change Runtime Type → T4)
- **Out of Memory**: Reduce num_inference_steps or batch size
- **Blurry Results**: Increase num_inference_steps or add more detail to your prompt

## License

MIT License - Feel free to use and modify for your projects

## Contributing

Contributions are welcome! Feel free to submit issues and pull requests.

## Acknowledgments

- [Stable Diffusion](https://github.com/CompVis/stable-diffusion) by CompVis, Stability AI
- [ControlNet](https://github.com/lllyasviel/ControlNet) by Lvmin Zhang
- [Diffusers](https://github.com/huggingface/diffusers) by Hugging Face
