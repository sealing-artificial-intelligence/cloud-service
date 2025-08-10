import zipfile
import os

def extract_zip(zip_path: str, extract_to: str = '/extracted') -> None:
    os.makedirs(extract_to, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

    print(f"Extracted '{zip_path}' to '{extract_to}'")

import os

def delete_file(file_path: str) -> None:
    if os.path.isfile(file_path):
        os.remove(file_path)
        print(f"Deleted file: {file_path}")
    else:
        print(f"File not found: {file_path}")

def is_image_file(file_path):
    return file_path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"))

def apply_to_images_in_dir(func, func_args, dir_path):
    for root, _, files in os.walk(dir_path):
        for filename in files:
            full_path = os.path.join(root, filename)
            if is_image_file(full_path):
                try:
                    func(full_path, *func_args)
                except Exception as e:
                    print(f"Error processing {full_path}: {e}")

def delete_all_files_in_dir(dir_path):
    if not os.path.isdir(dir_path):
        raise ValueError(f"{dir_path} is not a valid directory")

    for filename in os.listdir(dir_path):
        file_path = os.path.join(dir_path, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)
            print(f"Deleted file: {file_path}")
