import os, torch
from skimage import io
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np

# -----------------------------------------------------       
# Define a custom Dataset class for loading images and masks
# -----------------------------------------------------


class SegmentationDataset(Dataset):
    def __init__(self, dataset_root, image_subdir="images", mask_subdir="masks"):
        exts=("png","jpg","jpeg","tif","tiff","bmp")
        self.image_dir = os.path.join(dataset_root, image_subdir)
        self.mask_dir  = os.path.join(dataset_root, mask_subdir)
        self.grayscale = True
        exts = tuple(e.lower().lstrip('.') for e in exts)

        def keep(fname):
            return os.path.isfile(os.path.join(self.image_dir, fname)) and os.path.splitext(fname)[1].lower().lstrip('.') in exts

        def keep_m(fname):
            return os.path.isfile(os.path.join(self.mask_dir, fname)) and os.path.splitext(fname)[1].lower().lstrip('.') in exts

        imgs = sorted([f for f in os.listdir(self.image_dir) if keep(f)])
        msks = sorted([f for f in os.listdir(self.mask_dir)  if keep_m(f)])
        img_stems = {os.path.splitext(f)[0].lower(): f for f in imgs}
        msk_stems = {os.path.splitext(f)[0].lower(): f for f in msks}
        img_by_stem = {os.path.splitext(f)[0].lower(): f for f in imgs}
        msk_by_stem = {os.path.splitext(f)[0].lower(): f for f in msks}
        missing_images = sorted(s for s in img_stems.keys() - msk_stems.keys())
        missing_masks  = sorted(s for s in msk_stems.keys() - img_stems.keys())
        if missing_masks : print("Missing masks: ", missing_masks)
        if missing_images: print("Missing images: ", missing_images)
        # Keep only strictly matched pairs (intersection)
        common = sorted(img_stems.keys() & msk_stems.keys())
        self.image_filenames = [img_by_stem[s] for s in common]
        self.mask_filenames  = [msk_by_stem[s] for s in common]
        
    def _quantile_minmax(self, img_np: np.ndarray, low_q=0.01, high_q=0.98) -> np.ndarray:
        x = img_np.astype(np.float32, copy=True)
        lo = np.quantile(x, low_q)
        hi = np.quantile(x, high_q)
        x = np.clip(x, lo, hi)
        x = (x - lo) / (hi - lo)
        return x
        
    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_filenames[idx])
        mask_path = os.path.join(self.mask_dir, self.mask_filenames[idx])
        image = io.imread(img_path, as_gray=True).astype(np.float32)
        image = self._quantile_minmax(image)
        mask = io.imread(mask_path, as_gray=True)
        image = torch.from_numpy(image).unsqueeze(0).float() # Add channel dimension and convert to float
        mask = torch.from_numpy(mask).long() # Convert to Long tensor for CrossEntropyLoss
        return image, mask

    def get_num_classes(self):
        """
        Returns max_label + 1 across all masks.
        Assumes labels are 0..K-1 (contiguous).
        """
        global_max = -1
        for fname in self.mask_filenames:
            arr = io.imread(os.path.join(self.mask_dir, fname), as_gray=True)
            if arr.dtype != np.uint8 and arr.max() <= 1.0:
                arr = np.rint(arr).astype(np.int64)
            else:
                arr = arr.astype(np.int64)

            m = int(arr.max()) if arr.size else -1
            if m > global_max:
                global_max = m


        return global_max + 1
