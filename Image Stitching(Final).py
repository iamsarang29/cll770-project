# -*- coding: utf-8 -*-
"""
Created on Mon Jun  2 13:13:00 2025

@author: tsatt
"""

import cv2
import numpy as np
import math
import os
import re

def load_images_from_folder(folder_path, target_size=None):
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

    def extract_index(filename):
        match = re.search(r'Slice(\d+)', filename)
        return int(match.group(1)) if match else float('inf')

    image_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path)
                   if f.lower().endswith(exts)]

    # Sort by slice number
    image_paths.sort(key=lambda x: extract_index(os.path.basename(x)))

    if not image_paths:
        raise ValueError("No images found in the folder.")

    images = [cv2.imread(p) for p in image_paths]
    if any(img is None for img in images):
        raise FileNotFoundError("One or more images could not be loaded.")

    if target_size is None:
        h, w = images[0].shape[:2]
        target_size = (w, h)

    resized = [cv2.resize(img, target_size) for img in images]
    return resized, target_size

def create_zigzag_order(images, images_per_row):
    ordered = []
    total = len(images)
    for i in range(0, total, images_per_row):
        row_images = images[i:i + images_per_row]
        if (i // images_per_row) % 2 == 1:
            row_images = row_images[::-1]
        ordered.extend(row_images)
    return ordered

def create_canvas(images, images_per_row):
    if not images:
        raise ValueError("No images to arrange.")

    h, w = images[0].shape[:2]
    rows = math.ceil(len(images) / images_per_row)

    canvas = np.zeros((rows * h, images_per_row * w, 3), dtype=np.uint8)

    for idx, img in enumerate(images):
        row = idx // images_per_row
        col = idx % images_per_row
        x, y = col * w, row * h
        canvas[y:y+h, x:x+w] = img

    return canvas

if __name__ == "__main__":
    folder_path = r"C:\Users\tsatt\OneDrive\Desktop\NTNU Project\Stationary objects"  # Replace with your folder path
    images_per_row = 13
    batch_size = 260

    all_images, size = load_images_from_folder(folder_path)

    total_batches = math.ceil(len(all_images) / batch_size)

    for batch_num in range(total_batches):
        start = batch_num * batch_size
        end = min(start + batch_size, len(all_images))
        batch_images = all_images[start:end]

        ordered_images = create_zigzag_order(batch_images, images_per_row)
        panorama = create_canvas(ordered_images, images_per_row)
        
        
        folder_path = r"C:\Users\tsatt\OneDrive\Desktop\Stitching results"

        output_path = os.path.join(folder_path, f"zigzag_batch_{batch_num + 1}.jpg")
        
        cv2.imwrite(output_path, panorama)
        print(f"Saved batch {batch_num + 1} to: {output_path}")
