import matplotlib.pyplot as plt
import csv
from skimage import io
from IPython.display import display, HTML
import numpy as np
import csv, random, os, torch
import pandas as pd

def define_HTML_class():
    display(HTML("""<style>.message { color:#b00000; background:#ffecec; border:1px solid #ffb3b3; padding:8px; border-radius:4px;}</style>"""))

# -----------------------------------------------------       
# Visualize random raw images and masks
# -----------------------------------------------------
def visualization_images(dataset, num_images_to_visualize=3, num_classes=4):
    num_images = min(num_images_to_visualize, len(dataset))
    plt.figure(figsize=(8, num_images * 2))
    indices_to_visualize = random.sample(range(len(dataset)), num_images)
    for i, idx in enumerate(indices_to_visualize):
        image, mask = dataset[idx]
        cmap = plt.get_cmap('viridis', num_classes)
        colored_mask = cmap(mask)[:, :, :3]
        colored_mask = (colored_mask * 255).astype(np.uint8)
        # Plot the image
        plt.subplot(num_images_to_visualize, 2, 2 * i + 1)
        plt.imshow(image[0], cmap='gray')
        plt.title(f"Image: {dataset.image_filenames[idx]}")
        plt.axis('off')
        # Plot the mask
        plt.subplot(num_images_to_visualize, 2, 2 * i + 2)
        plt.imshow(colored_mask) # Use colored_mask
        plt.title(f"Mask: {dataset.mask_filenames[idx]}")
        plt.axis('off')

    plt.tight_layout()
    plt.show()


# -----------------------------------------------------       
# Visualize random raw images, ground-truth and prediction
# -----------------------------------------------------
def visualize_prediction(model, subset, loss, device, sample_idx=0, model_path=None):
    model.eval()
    with torch.no_grad():
        img, msk = subset[sample_idx] 
        inp = img.unsqueeze(0).to(device) 
        logits = model(inp) 
        C = logits.shape[1]
        if C == 1:
            p1 = torch.sigmoid(logits)
            probs = torch.cat([1.0 - p1, p1], dim=1)
            K = 2
        else:
            probs = torch.softmax(logits, dim=1)
            K = C

        pred = probs.argmax(dim=1).squeeze(0).cpu().numpy()

        # Prepare raw grayscale image for display
        img_show = img.squeeze(0).cpu()
        msk_np = msk.cpu().numpy()
        K = max(K, int(msk_np.max()) + 1, int(pred.max()) + 1)

        cmap = plt.get_cmap('viridis', K)
        gt_rgb   = (cmap(msk_np)[:, :, :3] * 255).astype(np.uint8)
        pred_rgb = (cmap(pred)[:,   :, :3] * 255).astype(np.uint8)

        # Plot
        plt.figure(figsize=(8, 4))
        plt.subplot(1, 3, 1); plt.imshow(img_show, cmap='gray'); plt.title(f"Image [{sample_idx}]"); 
        plt.axis('off')
        plt.subplot(1, 3, 2); plt.imshow(gt_rgb);  plt.title("Ground Truth");  
        plt.axis('off')
        plt.subplot(1, 3, 3); plt.imshow(pred_rgb);plt.title(f"Prediction{loss:0.4f}");    
        plt.axis('off')
 
        if model_path is not None:
            plt.savefig(os.path.join(model_path, 'last_result_training.png'), dpi=150, bbox_inches="tight")
            plt.savefig(os.path.join(model_path, 'last_result_training.pdf'), bbox_inches="tight")
        plt.show()
 
# -----------------------------------------------------       
# Create a table with statistical information
# -----------------------------------------------------
def display_stats(dataset, num_classes=4):
    data = []
    for i, filename in enumerate(dataset.image_filenames):
        image, mask = dataset[i]
        image = image[0].numpy()
        unique_classes, counts = np.unique(mask, return_counts=True)
        class_pixel_counts = dict(zip(unique_classes, counts))
        row_data = [filename, image.shape, np.min(image), np.max(image), np.mean(image), np.std(image)]
        for class_id in range(num_classes): # Assuming class IDs are 0 to num_classes - 1
            row_data.append(class_pixel_counts.get(class_id, 0))
        data.append(row_data)
    columns = ['Filename', 'Shape', 'Min Value', 'Max Value', 'Mean Value', 'Std Deviation']
    for class_id in range(num_classes): columns.append(f'Class {class_id} Pixel Count')
    df_stats = pd.DataFrame(data, columns=columns)
    display(df_stats)

# -----------------------------------------------------       
# Plot learning curves and save to disk
# -----------------------------------------------------
def plot_learning_curves(train_losses, val_losses, model_path, model_name):
    num_epochs = len(train_losses)
    plt.figure(figsize=(8,4))
    plt.plot(range(1, num_epochs+1), train_losses, label="Train")
    plt.plot(range(1, num_epochs+1), val_losses,   label="Validation")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training & Validation Loss"); plt.grid(True); plt.legend()
    plt.show()

    os.makedirs(model_path, exist_ok=True)
    fig_path = os.path.join(model_path, f"training_curves_{model_name}.png")
    pdf_path = os.path.join(model_path, f"training_curves_{model_name}.pdf")
    csv_path = os.path.join(model_path, f"training_curves_{model_name}.csv")

    plt.figure(figsize=(8,4))
    plt.plot(range(1, num_epochs+1), train_losses, label="Train")
    plt.plot(range(1, num_epochs+1), val_losses,   label="Validation")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training & Validation Loss"); plt.grid(True); plt.legend()
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["epoch","train_loss","val_loss"])
        for e, (tr, va) in enumerate(zip(train_losses, val_losses), start=1):
            w.writerow([e, tr, va])

    print(f"Saved curves to:\n  {fig_path}\n  {csv_path}\nTraining finished.")

