import torch
from compressai.zoo import mbt2018_mean
from PIL import Image
from torchvision.transforms import ToTensor, Resize
import matplotlib.pyplot as plt
import pickle
import numpy as np
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
model = mbt2018_mean(quality=8, pretrained=True).eval().to(device)

def compress_image(image_path, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    original_size = image.size
    resize = Resize((1024, 1024))
    image_resized = resize(image)
    image_tensor = ToTensor()(image_resized).unsqueeze(0).to(device)

    with torch.no_grad():
        compressed = model.compress(image_tensor)

    with open(f'{save_dir}/compressed.bin', "wb") as f:
        pickle.dump(compressed, f)

    with open(f'{save_dir}/original_size.pkl', 'wb') as f:
        pickle.dump(original_size, f)

def decompress_image(dir, save_dir):
    with open(f"{dir}/compressed.bin", "rb") as f:
        compressed = pickle.load(f)

    with open(f'{dir}/original_size.pkl', 'rb') as f:
        original_size = pickle.load(f)

    with torch.no_grad():
        reconstructed = model.decompress(compressed["strings"], compressed["shape"])

    recon_np = reconstructed['x_hat'].squeeze().cpu().permute(1, 2, 0).numpy()
    recon_pil = Image.fromarray((recon_np * 255).astype('uint8'))

    recon_resized = recon_pil.resize(original_size, resample=Image.BILINEAR)
    recon_resized.save(f"{save_dir}/reconstructed_.png")
