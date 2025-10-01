import cv2
import numpy as np
from modelscope.pipelines import pipeline
from modelscope.hub.snapshot_download import snapshot_download
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
from pathlib import Path

save_dir = Path("./output")
save_dir.mkdir(parents=True, exist_ok=True)
model_dir = snapshot_download('AI-ModelScope/GroundingDINO')
pipe = pipeline('grounding-dino-task', model=model_dir)

def calculate_iou(box1, box2):
    """计算两个边界框的IoU (Intersection over Union)"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # 计算交集
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    # 如果没有交集
    if inter_x_min >= inter_x_max or inter_y_min >= inter_y_max:
        return 0
    
    # 计算交集面积
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # 计算各自面积
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    
    # 计算IoU
    iou = inter_area / (area1 + area2 - inter_area)
    return iou

def extract_shipping_labels(image_path):
    image_name = image_path.stem

    inputs = {
        "IMAGE_PATH": str(image_path),
        # "TEXT_PROMPT": "extract every shipping label",
        "TEXT_PROMPT": "every EMS standard express waybill",

        "BOX_TRESHOLD": 0.15,
        "TEXT_TRESHOLD": 0.15
    }
    output = pipe(inputs)
    print(output)

    # 保存标注图像
    cv2.imwrite(str(save_dir / f"{image_name}_annotated.jpg"), output["annotated_frame"])

    # 从原始图像中裁剪并保存每个检测框
    original_image = cv2.imread(str(image_path))
    boxes = output["boxes"]
    h, w = original_image.shape[:2]

    # 存储已保存的边界框，用于后续的IoU比较
    saved_boxes = []
    saved_count = 0

    # 遍历每个检测框并保存
    for i, box in enumerate(boxes):
        # 将归一化的坐标转换为像素坐标
        x_center, y_center, width, height = box
        x1 = int((x_center - width/2) * w)
        y1 = int((y_center - height/2) * h)
        x2 = int((x_center + width/2) * w)
        y2 = int((y_center + height/2) * h)
        box_width = x2 - x1
        box_height = y2 - y1
        
        # 忽略过大尺寸的框
        if box_width > 0.7 * w or box_height > 0.7 * h:
            continue
        
        # 确保坐标在图像范围内
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        # 构造当前边界框
        current_box = [x1, y1, x2, y2]
        
        # 检查当前框是否与已保存的框有较大的IoU
        should_skip = False
        for saved_box in saved_boxes:
            iou = calculate_iou(current_box, saved_box)
            if iou > 0.5:
                should_skip = True
                break
        
        # 如果IoU过大，则跳过当前框
        if should_skip:
            print(f"Skipping box {i} due to high IoU with previously saved boxes")
            continue
        
        # 裁剪图像
        cropped_image = original_image[y1:y2, x1:x2]
        
        # 保存裁剪后的图像
        filename = save_dir / f"{image_name}_{saved_count}.jpg"
        print(f"Extracting box {i}, save to: {filename}")
        cv2.imwrite(str(filename), cropped_image)
        print(f"Saved {filename}")
        
        # 将当前框添加到已保存的框列表中
        saved_boxes.append(current_box)
        saved_count += 1

    print(f"Total {saved_count} boxes extracted and saved to '{save_dir}' directory")

if __name__ == "__main__":
    import sys
    image_dir = sys.argv[1]
    for image_path in Path(image_dir).glob("*.jpg"):
        if "102553" not in image_path.name:
            continue
        extract_shipping_labels(image_path)
        break
