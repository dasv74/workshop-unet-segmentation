import os, shutil, random
import numpy as np
from skimage import io, util
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
import pandas as pd
from IPython.display import display

def iou_per_class(pred: np.ndarray, target: np.ndarray, num_classes: int, ignore_index=None):
    """pred/target: (H,W) int; returns list length num_classes"""
    ious = []
    if ignore_index is not None:
        mask = target != ignore_index
    else:
        mask = np.ones_like(target, dtype=bool)
    for c in range(num_classes):
        p = (pred == c) & mask
        t = (target == c) & mask
        inter = np.logical_and(p, t).sum()
        union = np.logical_or(p, t).sum()
        ious.append(np.nan if union == 0 else inter / union)
    return ious

def mean_iou(ious):
    vals = [v for v in ious if not np.isnan(v)]
    return float(np.mean(vals)) if len(vals) else float("nan")

def show_example(model, ds, idx, num_colors=None, binary_thresh=0.5, model_path=None):
    model.eval()
    with torch.no_grad():
        img, gt = ds[idx] 
        logits = model(img.unsqueeze(0))  # (1,C,H,W)
        if logits.shape[1] == 1:  # binary model
            pred = (torch.sigmoid(logits) > binary_thresh).long().squeeze(1)[0]; K = 2
        else:                     # multi-class
            pred = logits.argmax(dim=1)[0];  K = logits.shape[1]
        # tensors -> numpy labels
        pred_np  = pred.numpy().astype(np.int64)
        gt_np    = gt.numpy().astype(np.int64)
        img_show = img.squeeze(0).float()
        img_show = (img_show.clamp(0, 1).numpy() * 255).astype(np.uint8)

        errors = (pred_np != gt_np)  # boolean mask HxW

        plt.figure(figsize=(16, 4))
        plt.subplot(1, 4, 1); plt.imshow(img_show, cmap='gray'); plt.title(f"Image #{idx}"); plt.axis('off')
        plt.subplot(1, 4, 2); plt.imshow(gt_np); plt.title("Ground Truth");  plt.axis('off')
        plt.subplot(1, 4, 3); plt.imshow(pred_np); plt.title("Prediction"); plt.axis('off')
        plt.subplot(1, 4, 4); plt.imshow(errors); plt.title("Misclassified"); plt.axis('off')
        plt.show()
        if model_path is not None:
            plt.savefig(os.path.join(model_path, f'prediction_{idx:04d}.png'), dpi=150, bbox_inches="tight")
            plt.savefig(os.path.join(model_path, f'prediction_{idx:04d}.pdf'), bbox_inches="tight")
    
def confusion_matrix_counts(pred_flat: np.ndarray, tgt_flat: np.ndarray, num_classes: int):
    """Return (C,C) counts without sklearn."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    # filter out any ignore labels if needed (assumes none here)
    for p, t in zip(pred_flat, tgt_flat):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm

def plot_confusion_matrix(cm: np.ndarray, normalize=False, model_path=None):
    m = cm.astype(np.float64)
    title = "Confusion Matrix (counts)"
    if normalize:
        row_sums = m.sum(axis=1, keepdims=True)
        m = np.divide(m, np.maximum(row_sums, 1), where=row_sums>0)
        title = "Confusion Matrix (row-normalized)"
    plt.figure(figsize=(5,4))
    plt.imshow(m, interpolation='nearest', cmap='Blues')
    plt.title(title); plt.colorbar()
    ticks = np.arange(cm.shape[0])
    plt.xticks(ticks, ticks); plt.yticks(ticks, ticks)
    plt.xlabel("Predicted"); plt.ylabel("True")
    # annotate
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            txt = f"{m[i,j]:.2f}" if normalize else f"{cm[i,j]}"
            plt.text(j, i, txt, ha="center", va="center", fontsize=8)
    plt.tight_layout(); 
    plt.show()
    if model_path is not None:
        if normalize==False:
            plt.savefig(os.path.join(model_path, f'confusion_matrix.png'), dpi=150, bbox_inches="tight")
            plt.savefig(os.path.join(model_path, f'confusion_matrix.png'), bbox_inches="tight")
        else:
            plt.savefig(os.path.join(model_path, f'confusion_matrix_normalized.png'), dpi=150, bbox_inches="tight")
            plt.savefig(os.path.join(model_path, f'confusion_matrix_normalized.pdf'), bbox_inches="tight")

@torch.no_grad()
def predict_labels(model, x, binary_thresh=0.5):
    """x: (N,1,H,W) -> labels (N,H,W) long"""
    logits = model(x)
    if logits.shape[1] == 1:  # binary
        pred = (torch.sigmoid(logits) > binary_thresh).long().squeeze(1)
        num_out = 2
    else:
        pred = logits.argmax(dim=1)
        num_out = logits.shape[1]
    return pred, num_out

def prediction(model, dataset, verbose=False):
    model.eval()
    test_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    if verbose==True: print(f'Prediction on {len(test_loader)} images')

    all_cm, num_classes_eff = None, None
    accs, rows = [], []
    total_correct, total_pixels = 0, 0
    with torch.no_grad():
        for idx, (img, gt) in enumerate(test_loader):
            pred, nc = predict_labels(model, img)
            if num_classes_eff is None: num_classes_eff = int(max(nc, int(gt.max().item()) + 1))
            p = pred.squeeze(0)   # (H,W)
            g = gt.squeeze(0)     # (H,W)
            # per-image accuracy
            correct = (p == g).sum().item()
            pixels  = g.numel()
            acc     = correct / max(1, pixels)
            accs.append(acc)
            #fname = getattr(dataset.image_filenames[idx], "image_filenames", [f"{idx:05d}.png"])[idx]
            rows.append({"image": f'{idx}', "accuracy": acc})
            total_correct += correct
            total_pixels  += pixels
            # confusion matrix accumulation
            cm = confusion_matrix_counts(p.view(-1).numpy(),  g.view(-1).numpy(), num_classes=num_classes_eff)
            all_cm = cm if all_cm is None else (all_cm + cm)
            if verbose==True: print('.', end='', flush=True)
    if verbose==True: print()
    mean_acc    = float(np.mean(accs)) if accs else float('nan')
    std_acc     = float(np.std(accs))  if accs else float('nan')
    overall_acc = total_correct / max(1, total_pixels)
    accuracy = (overall_acc, mean_acc, std_acc)
    return accuracy, all_cm, num_classes_eff 

def print_accuracy_per_class(all_cm, num_classes_eff):
    if all_cm is not None:
        row_sums = all_cm.sum(axis=1) 
        correct  = np.diag(all_cm) 
        acc_per_class = np.where(row_sums > 0, correct / row_sums, np.nan)
        class_names = [f"class_{c}" for c in range(num_classes_eff)]
        df_per_class = pd.DataFrame({"class": class_names, "pixels": row_sums, "correct": correct, "accuracy": acc_per_class})
        with pd.option_context("display.precision", 4): display(df_per_class)
        mAcc = np.nanmean(acc_per_class)
        print(f"Mean per-class accuracy (mAcc): {mAcc:.4f}")


def print_confusion_matrix(all_cm, model_path=None):
    if all_cm is not None:
        print("Confusion matrix (counts):")
        plot_confusion_matrix(all_cm, normalize=False,model_path=model_path)
        print("Confusion matrix (row-normalized):")
        plot_confusion_matrix(all_cm, normalize=True, model_path=model_path)    

def visualization_examples(model, test_dataset, SHOW_EXAMPLES=5, model_path=None):
    if SHOW_EXAMPLES > 0:
        n_show = min(SHOW_EXAMPLES, len(test_dataset))
        for i in range(n_show): show_example(model, test_dataset, i, model_path)