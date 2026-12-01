"""Slice TinyPerson train and validation images into overlapping 640x640 patches (40% overlap).
Remaps YOLO annotations to local patch coordinates when at least 40% of the box area remains visible.
Preserves background tiles without detections to align training patches with SAHI sliced inference."""

import os
import cv2
from pathlib import Path
from tqdm import tqdm

def slice_image_and_labels(img_path, labels_path, out_img_dir, out_label_dir, slice_size=640, overlap=0.4):
    """
    Slices a high-resolution image into tiles and maps YOLO bounding boxes to the new local patch coordinates.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return

    h_img, w_img = img.shape[:2]
    
    # Read YOLO format labels (class x_center y_center width height)
    boxes = []
    if labels_path.exists():
        with open(labels_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    x_c, y_c, w, h = map(float, parts[1:])
                    # Convert normalized coordinates to absolute pixels
                    x_min = (x_c - w / 2) * w_img
                    y_min = (y_c - h / 2) * h_img
                    x_max = (x_c + w / 2) * w_img
                    y_max = (y_c + h / 2) * h_img
                    boxes.append([cls_id, x_min, y_min, x_max, y_max])
    
    stride = int(slice_size * (1 - overlap))
    
    # Generate image tiles
    for y in range(0, h_img, stride):
        for x in range(0, w_img, stride):
            x1, y1 = x, y
            x2, y2 = x + slice_size, y + slice_size
            
            # Clamp borders to keep slices within image dimensions
            if x2 > w_img:
                x2 = w_img
                x1 = max(0, w_img - slice_size)
            if y2 > h_img:
                y2 = h_img
                y1 = max(0, h_img - slice_size)
                
            slice_img = img[y1:y2, x1:x2]
            slice_w, slice_h = x2 - x1, y2 - y1
            
            new_boxes = []
            for box in boxes:
                cls_id, b_x1, b_y1, b_x2, b_y2 = box
                
                # Compute intersection between bounding box and current slice
                inter_x1 = max(x1, b_x1)
                inter_y1 = max(y1, b_y1)
                inter_x2 = min(x2, b_x2)
                inter_y2 = min(y2, b_y2)
                
                if inter_x1 < inter_x2 and inter_y1 < inter_y2:
                    # Calculate original box area and intersection area
                    orig_area = (b_x2 - b_x1) * (b_y2 - b_y1)
                    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                    
                    # Keep annotation only if at least 40% of the instance remains inside the slice
                    if inter_area / orig_area > 0.40:
                        # Recalculate normalized YOLO coordinates relative to the slice
                        n_x_c = ((inter_x1 + inter_x2) / 2.0 - x1) / slice_w
                        n_y_c = ((inter_y1 + inter_y2) / 2.0 - y1) / slice_h
                        n_w = (inter_x2 - inter_x1) / slice_w
                        n_h = (inter_y2 - inter_y1) / slice_h
                        
                        # Clip values strictly within [0.0, 1.0]
                        n_x_c = max(0.0, min(1.0, n_x_c))
                        n_y_c = max(0.0, min(1.0, n_y_c))
                        n_w = max(0.0, min(1.0, n_w))
                        n_h = max(0.0, min(1.0, n_h))
                        
                        new_boxes.append(f"{cls_id} {n_x_c:.6f} {n_y_c:.6f} {n_w:.6f} {n_h:.6f}")
            
            # Save the cropped tile (saves all patches to preserve background context for SAHI)
            slice_name = f"{img_path.stem}_{y1}_{x1}"
            cv2.imwrite(str(out_img_dir / f"{slice_name}.jpg"), slice_img)
            
            # Write corresponding label file if targets exist in this slice
            if new_boxes:
                with open(out_label_dir / f"{slice_name}.txt", 'w') as f:
                    f.write("\n".join(new_boxes) + "\n")

def process_dataset(src_dir, dest_dir, slice_size=640, overlap=0.4):
    """
    Iterates through dataset splits (train/val) and applies slice cropping to all images.
    """
    src_dir = Path(src_dir)
    dest_dir = Path(dest_dir)
    
    for split in ['train', 'val']:
        src_img_dir = src_dir / 'images' / split
        src_lbl_dir = src_dir / 'labels' / split
        
        if not src_img_dir.exists():
            continue
            
        out_img_dir = dest_dir / 'images' / split
        out_lbl_dir = dest_dir / 'labels' / split
        
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)
        
        images = list(src_img_dir.glob('*.jpg')) + list(src_img_dir.glob('*.png'))
        print(f"\nProcessing {len(images)} images in '{split}' split...")
        
        for img_path in tqdm(images):
            label_path = src_lbl_dir / f"{img_path.stem}.txt"
            slice_image_and_labels(img_path, label_path, out_img_dir, out_lbl_dir, slice_size, overlap)

if __name__ == '__main__':
    # Define dataset paths
    ORIGINAL_DATASET = Path(r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\datasets\tinyperson")  # TODO: update path
    SLICED_DATASET = Path(r"C:\Users\nilmo\Desktop\4t-Curs-UPF\TFG\proves\tfg_training\datasets\tinyperson_sliced")  # TODO: update path
    
    print("Starting dataset slicing for TinyPerson...")
    process_dataset(ORIGINAL_DATASET, SLICED_DATASET, slice_size=640, overlap=0.4)
    print(f"\nSlicing finished successfully! Processed dataset stored at: {SLICED_DATASET}")