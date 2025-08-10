from diffusers import StableDiffusionPipeline
import torch
import numpy as np
import os

pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
pipe = pipe.to("cpu")

def generate_synthetic_images(prompt, num_images, dir=''):
    global pipe
    images = []

    if dir and not os.path.exists(dir):
        os.makedirs(dir)

    for i in range(num_images):
        seed = np.random.randint(0, 1_000_000)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        
        image = pipe(prompt, generator=generator).images[0]
        images.append(image)

        save_path = os.path.join(dir, f"generated_image_{i}.png") if dir else f"generated_image_{i}.png"
        image.save(save_path)

    return images

