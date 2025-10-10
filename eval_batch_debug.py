import os
import torch
import numpy as np
import cv2
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from tqdm import tqdm
from PIL import Image

from nets.yolo import YoloBody

# --- Data loading parts remain the same ---
CLASS_NAMES = [
    "people", "car", "bicycle", "electric bicycle",
    "basketball", "ping_pong", "goose", "cat", "bird", "UAV"
]

class Evdet200kCocoDataset(CocoDetection):
    def __init__(self, root_dir, split="test"):
        annotation_path = os.path.join(root_dir, "Event_Frame", "annotations", f"{split}.json")
        images_root = os.path.join(root_dir, "Event_Frame", "data")
        super().__init__(root=images_root, annFile=annotation_path)

    def __getitem__(self, index):
        img_id = self.ids[index]
        target = self.coco.loadAnns(self.coco.getAnnIds(imgIds=[img_id]))
        img_info = self.coco.loadImgs(img_id)[0]
        image_path = os.path.join(self.root, img_info['file_name'])
        image_np = cv2.imread(image_path)
        return image_np, target, img_info

def letterbox_collate_fn_corrected(batch):
    images, targets, img_infos = zip(*batch)
    processed_images, ratios = [], []
    input_size = (640, 640)

    for img in images:
        img_h, img_w = img.shape[:2]
        scale = min(input_size[0] / img_h, input_size[1] / img_w)
        ratios.append(scale)
        new_w, new_h = int(img_w * scale), int(img_h * scale)
        
        resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded_img = np.full((input_size[0], input_size[1], 3), 114, dtype=np.uint8)
        padded_img[0:new_h, 0:new_w] = resized_img
        
        padded_img = padded_img.transpose((2, 0, 1))
        padded_img = np.ascontiguousarray(padded_img, dtype=np.float32)
        
        processed_images.append(padded_img)
        
    images_batch = torch.from_numpy(np.array(processed_images))
    return images_batch, list(targets), list(img_infos), ratios

# --- CORE DEBUG LOGIC (Corrected) ---
def surgical_debug():
    # --- Parameters ---
    batch_size = 8
    num_workers = 4
    root_dir = "/home/lhl/Git/datasets/EvDET200K"
    model_path = "/home/lhl/Git/yolox-bilibili-event/yolox_only_weights.pth"
    phi = 's'
    num_classes = len(CLASS_NAMES)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- Load Data ---
    print("Loading dataset...")
    val_dataset = Evdet200kCocoDataset(root_dir, split="test")
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=letterbox_collate_fn_corrected)
    
    # --- Load Model ---
    print(f"Loading model from {model_path}...")
    model = YoloBody(num_classes=num_classes, phi=phi)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # --- Get a batch of data ---
    print("Fetching a batch of data for debugging...")
    images_batch, _, _, _ = next(iter(val_dataloader))
    images_batch = images_batch.to(device).float()
    
    # --- Layer-by-layer comparison ---
    print("\n--- BEGINNING LAYER-BY-LAYER SURGICAL DEBUG ---")
    
    batch_outputs = {}
    handles = []

    def get_activation_hook(name, outputs_dict):
        def hook(model, input, output):
            outputs_dict[name] = output.detach()
        return hook

    # Register hooks for BATCH mode
    for name, layer in model.named_modules():
        if len(list(layer.children())) == 0:
            handles.append(layer.register_forward_hook(get_activation_hook(name, batch_outputs)))

    print("Running BATCH mode...")
    with torch.no_grad():
        model(images_batch)

    # Remove batch hooks
    for handle in handles:
        handle.remove()

    # --- Run LOOP mode ---
    loop_outputs = {}
    print("Running LOOP mode...")
    for i in tqdm(range(batch_size), desc="Looping..."):
        loop_outputs[i] = {}
        handles = [] # Reset handles for each loop iteration
        
        for name, layer in model.named_modules():
            if len(list(layer.children())) == 0:
                handles.append(layer.register_forward_hook(get_activation_hook(name, loop_outputs[i])))
        
        with torch.no_grad():
            model(images_batch[i].unsqueeze(0))
        
        # Remove hooks after each single image forward pass
        for handle in handles:
            handle.remove()

    # --- Compare Results ---
    print("\n--- COMPARING LAYER OUTPUTS ---")
    found_discrepancy = False
    for name in batch_outputs.keys():
        if all(name in loop_outputs[i] for i in range(batch_size)):
            concatenated_loop_output = torch.cat([loop_outputs[i][name] for i in range(batch_size)], dim=0)
            
            batch_output = batch_outputs[name]
            # Ensure shapes match before comparing
            if batch_output.shape != concatenated_loop_output.shape:
                print(f"Layer: {name:<40} | SKIPPED (Shape Mismatch: Batch={batch_output.shape}, Loop={concatenated_loop_output.shape})")
                continue

            abs_diff = torch.abs(batch_output - concatenated_loop_output).mean().item()

            print(f"Layer: {name:<40} | Mean Absolute Difference: {abs_diff:.8f}")

            if abs_diff > 1e-6:
                print("\n" + "="*80)
                print(f"🚨🚨🚨 FOUND FIRST SIGNIFICANT DISCREPANCY! 🚨🚨🚨")
                print(f"Layer Name: [ {name} ]")
                print(f"Mean Absolute Difference: {abs_diff}")
                print("The problem is located in or immediately before this layer.")
                print("Please check the implementation of this layer in your model files (e.g., nets/yolo.py, nets/darknet.py).")
                print("="*80)
                found_discrepancy = True
                break
    
    if not found_discrepancy:
        print("\n" + "="*80)
        print("✅✅✅ NO DISCREPANCY FOUND IN ANY LAYER.✅✅✅")
        print("This is extremely unusual. It suggests the issue might be related to CUDA synchronization or a non-deterministic operation not captured by this debug method.")
        print("="*80)


if __name__ == "__main__":
    surgical_debug()