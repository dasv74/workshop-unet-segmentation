import os, shutil, random
import numpy as np
from skimage import io, util

# -----------------------------------------------------
# Simulation: create a dataset of randon squares
# -----------------------------------------------------    
def simulate_dataset_squares(project, image_size, type_name, n_imgs, class_properties: dict):
    """
    Create a dummy dataset with square blobs per class and save PNG images/masks.
    project: root directory for dataset
    image_size: width==height in pixelscounts per split)
    num_classes: total classes (0..num_classes-1)
    class_properties: per-class intensity params: {c: {"mean": float, "std": float}}
    """
    random.seed(1234)
    num_squares_per_class = 10
    num_classes = len(class_properties)
    square_size_range: tuple = (image_size//12, image_size//8)
    imgd = os.path.join(project, type_name, "images")
    maskd = os.path.join(project, type_name, "masks")
    if os.path.exists(imgd): shutil.rmtree(imgd)
    if os.path.exists(maskd): shutil.rmtree(maskd)
    os.makedirs(imgd, exist_ok=True)
    os.makedirs(maskd, exist_ok=True)

    print(f"Generating {n_imgs} images in {imgd} and {maskd}")
    for i in range(n_imgs):
        image = np.zeros((image_size, image_size), dtype=np.float32)
        mask  = np.zeros((image_size, image_size), dtype=np.uint8)
        for class_id in range(num_classes):
            mean_val = float(class_properties[class_id]["mean"])
            std_val  = float(class_properties[class_id]["std"])
            for _ in range(num_squares_per_class):
                size = random.randint(square_size_range[0], square_size_range[1])
                x = random.randint(0, image_size - size)
                y = random.randint(0, image_size - size)
                square = np.random.normal(mean_val, std_val, (size, size))
                square = np.clip(square, 0, 255)
                image[y:y+size, x:x+size] = square
                mask[y:y+size, x:x+size]  = class_id  # last draw wins (overlap allowed)

        image_u8 = util.img_as_ubyte(np.clip(image, 0, 255) / 255.0) # scale to [0,1] then uint8
        mask_u8  = mask.astype(np.uint8)
        io.imsave(os.path.join(imgd,  f"{i:04d}.png"), image_u8)
        io.imsave(os.path.join(maskd, f"{i:04d}.png"), mask_u8)
   