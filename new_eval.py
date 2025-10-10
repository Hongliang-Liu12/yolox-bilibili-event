import os
import json
import time
import torch
import numpy as np
import cv2

from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from tqdm import tqdm
from PIL import Image # <--- Import the Image module from Pillow

# 导入您项目中的模型和工具
from nets.yolo import YoloBody
from utils.utils import (cvtColor, get_classes, preprocess_input, resize_image)
from utils.utils_bbox import decode_outputs, non_max_suppression

# 导入COCO评估工具
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# --- 步骤 1: 复用并集成您之前创建的DataLoader ---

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

        # Read with OpenCV
        image_np = cv2.imread(image_path)
        # BGR to RGB
        image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        
        return image_np, target, img_info
        
def letterbox_collate_fn(batch):
    """
    为评估定制的collate_fn, 包含letterbox预处理
    """
    images, targets, img_infos = zip(*batch)
    
    processed_images = []
    image_shapes = []
    
    for img in images:
        image_shape = np.array(np.shape(img)[0:2])
        image_shapes.append(image_shape)
        
        # --- FIX: Convert NumPy array to PIL Image before resizing ---
        img_pil = Image.fromarray(img)
        image_data = resize_image(img_pil, (640, 640), True)
        # -------------------------------------------------------------
        
        image_data = np.transpose(preprocess_input(np.array(image_data, dtype=np.float32)), (2, 0, 1))
        processed_images.append(image_data)
        
    images_batch = torch.from_numpy(np.array(processed_images))
    
    return images_batch, list(targets), list(img_infos), list(image_shapes)

# --- 步骤 2: 实现完整的评估流程 ---

def evaluate_model():
    # --- 参数配置 ---
    root_dir = "/home/lhl/Git/datasets/EvDET200K"
    model_path = "/home/lhl/Git/yolox-bilibili-event/yolox_only_weights.pth"
    phi = 's'
    num_classes = len(CLASS_NAMES)
    input_shape = (640, 640)
    confidence = 0.001
    nms_iou = 0.65
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 1. 加载数据集 ---
    print("Loading dataset...")
    val_dataset = Evdet200kCocoDataset(root_dir, split="test")
    val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, collate_fn=letterbox_collate_fn)
    
    coco_gt = val_dataset.coco
    
    # --- 2. 加载模型 ---
    print(f"Loading model from {model_path}...")
    model = YoloBody(num_classes=num_classes, phi=phi)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device).eval()
    print("Model loaded.")

    # --- 3. 评估循环 ---
    print("Starting evaluation...")
    results = []
    total_forward_time = 0
    total_nms_time = 0
    
    for images, targets, img_infos, image_shapes in tqdm(val_dataloader, desc="Evaluating"):
        images = images.to(device)
        
        with torch.no_grad():
            start_time = time.time()
            outputs = model(images)
            total_forward_time += (time.time() - start_time)
            
            start_time = time.time()
            outputs = decode_outputs(outputs, input_shape)
            outputs = non_max_suppression(outputs, num_classes, input_shape, 
                                          image_shapes[0], True, conf_thres=confidence, nms_thres=nms_iou)
            total_nms_time += (time.time() - start_time)

            if outputs[0] is not None:
                top_label = np.array(outputs[0][:, 6], dtype='int32')
                top_conf = outputs[0][:, 4] * outputs[0][:, 5]
                top_boxes = outputs[0][:, :4]

                for i, c in list(enumerate(top_label)):
                    predicted_class = c + 1
                    box             = top_boxes[i]
                    score           = float(top_conf[i])
                    x1, y1, x2, y2 = box
                    coco_box = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                    
                    result = {
                        "image_id": img_infos[0]['id'],
                        "category_id": predicted_class,
                        "bbox": coco_box,
                        "score": score,
                    }
                    results.append(result)

    # --- 4. 计算并打印评估结果 ---
    if len(results) == 0:
        print("No detections were made.")
        return
        
    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # --- 5. 打印推理时间 ---
    num_images = len(val_dataset)
    avg_forward_ms = (total_forward_time / num_images) * 1000
    avg_nms_ms = (total_nms_time / num_images) * 1000
    avg_inference_ms = avg_forward_ms + avg_nms_ms
    
    print("\n--- Inference Time ---")
    print(f"Average forward time: {avg_forward_ms:.2f} ms, Average NMS time: {avg_nms_ms:.2f} ms, Average inference time: {avg_inference_ms:.2f} ms")
    
    # --- 6. 打印每个类别的AP和AR ---
    print("\n--- Per Class AP & AR ---")
    print_per_class_stats(coco_eval)


def print_per_class_stats(coco_eval):
    """
    打印每个类别的AP和AR
    """
    precisions = coco_eval.eval['precision']
    precision = precisions[0, :, :, 0, 2]

    recalls = coco_eval.eval['recall']
    recall = recalls[0, :, 0, 2]

    ap = [np.mean(precision[:, i]) for i in range(precision.shape[1])]
    ar = [np.mean(recall[:, i]) for i in range(recall.shape[1])]

    print("per class AP:")
    header = "| {:<18} | {:<7}| {:<11} | {:<7}| {:<11} | {:<7}|".format(
        "class", "AP", "class", "AP", "class", "AP"
    )
    print(header)
    print("|" + "-" * (len(header) - 2) + "|")

    row_data = []
    for i, class_name in enumerate(CLASS_NAMES):
        row_data.append("{:<18}".format(class_name))
        row_data.append("{:<7.3f}".format(ap[i] * 100))
        if (i + 1) % 3 == 0 or i == len(CLASS_NAMES) - 1:
            # Fill remaining columns if the last row is not full
            while len(row_data) < 6:
                row_data.append("")
                row_data.append("")
            print(f"| {row_data[0]} | {row_data[1]} | {row_data[2]} | {row_data[3]} | {row_data[4]} | {row_data[5]} |")
            row_data = []
            
    print("\nper class AR:")
    header = "| {:<18} | {:<7}| {:<11} | {:<7}| {:<11} | {:<7}|".format(
        "class", "AR", "class", "AR", "class", "AR"
    )
    print(header)
    print("|" + "-" * (len(header) - 2) + "|")

    row_data = []
    for i, class_name in enumerate(CLASS_NAMES):
        row_data.append("{:<18}".format(class_name))
        row_data.append("{:<7.3f}".format(ar[i] * 100))
        if (i + 1) % 3 == 0 or i == len(CLASS_NAMES) - 1:
            while len(row_data) < 6:
                row_data.append("")
                row_data.append("")
            print(f"| {row_data[0]} | {row_data[1]} | {row_data[2]} | {row_data[3]} | {row_data[4]} | {row_data[5]} |")
            row_data = []


if __name__ == "__main__":
    evaluate_model()