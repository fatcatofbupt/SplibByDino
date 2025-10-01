import cv2
import numpy as np
from modelscope.pipelines import pipeline
from modelscope.hub.snapshot_download import snapshot_download
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
from pathlib import Path
import copy

save_dir = Path("./output")
save_dir.mkdir(parents=True, exist_ok=True)
model_dir = snapshot_download('AI-ModelScope/GroundingDINO')
pipe = pipeline('grounding-dino-task', model=model_dir)

def rotate_image(image, angle):
    """旋转图像"""
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    
    # 获取旋转矩阵
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # 计算旋转后的边界尺寸
    cos_angle = abs(rotation_matrix[0, 0])
    sin_angle = abs(rotation_matrix[0, 1])
    new_width = int((height * sin_angle) + (width * cos_angle))
    new_height = int((height * cos_angle) + (width * sin_angle))
    
    # 调整旋转中心
    rotation_matrix[0, 2] += (new_width / 2) - center[0]
    rotation_matrix[1, 2] += (new_height / 2) - center[1]
    
    # 执行旋转
    rotated_image = cv2.warpAffine(image, rotation_matrix, (new_width, new_height))
    return rotated_image, rotation_matrix, (width, height)

def rotate_boxes_back(boxes, rotation_matrix, original_shape, angle):
    """将检测框坐标旋转回原始图像坐标系"""
    if len(boxes) == 0:
        return boxes
    
    original_width, original_height = original_shape
    rotated_boxes = []
    
    # 获取逆向旋转矩阵
    inverse_matrix = cv2.invertAffineTransform(rotation_matrix)
    
    for box in boxes:
        x_center, y_center, width, height = box
        
        # 将归一化坐标转换为旋转后图像的像素坐标
        rot_img_height, rot_img_width = original_height, original_width
        if angle in [90, 270]:
            rot_img_height, rot_img_width = original_width, original_height
            
        # 计算旋转后图像的实际尺寸（考虑了旋转导致的画布扩展）
        cos_angle = abs(np.cos(np.radians(angle)))
        sin_angle = abs(np.sin(np.radians(angle)))
        new_width = int((original_height * sin_angle) + (original_width * cos_angle))
        new_height = int((original_height * cos_angle) + (original_width * sin_angle))
        
        # 转换为中心点坐标（像素）
        px_center_x = x_center * new_width
        px_center_y = y_center * new_height
        
        # 应用逆向变换
        original_center = np.array([px_center_x, px_center_y, 1])
        transformed_center = inverse_matrix @ original_center
        
        # 转换回归一化坐标（相对于原始图像尺寸）
        orig_x_center = transformed_center[0] / original_width
        orig_y_center = transformed_center[1] / original_height
        
        # 宽度和高度也需要相应调整
        orig_width = width * (new_width / original_width)
        orig_height = height * (new_height / original_height)
        
        rotated_boxes.append([orig_x_center, orig_y_center, orig_width, orig_height])
    
    return np.array(rotated_boxes)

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

def boxes_nms(boxes, iou_threshold=0.5):
    """使用NMS去除重复的边界框"""
    if len(boxes) == 0:
        return boxes
    
    # 将boxes转换为[x1, y1, x2, y2]格式用于计算IoU
    boxes_xyxy = []
    for box in boxes:
        x_center, y_center, width, height = box
        x1 = x_center - width/2
        y1 = y_center - height/2
        x2 = x_center + width/2
        y2 = y_center + height/2
        boxes_xyxy.append([x1, y1, x2, y2])
    
    # 按照某种标准排序（这里简化处理）
    keep_indices = []
    removed_indices = set()
    
    for i in range(len(boxes)):
        if i in removed_indices:
            continue
            
        keep_indices.append(i)
        
        for j in range(i+1, len(boxes)):
            if j in removed_indices:
                continue
                
            iou = calculate_iou(boxes_xyxy[i], boxes_xyxy[j])
            if iou > iou_threshold:
                removed_indices.add(j)
    
    # 返回保留的boxes
    filtered_boxes = [boxes[i] for i in keep_indices]
    return filtered_boxes

def extract_shipping_labels_multi_angle(image_path):
    image_name = image_path.stem
    original_image = cv2.imread(str(image_path))
    
    if original_image is None:
        print(f"无法读取图像: {image_path}")
        return
    
    all_boxes = []
    angles = [0, 90, 180, 270]  # 360度等同于0度，所以不需要
    
    # 对每个角度进行检测
    for angle in angles:
        print(f"Processing angle: {angle} degrees")
        
        if angle == 0:
            # 不旋转的情况
            rotated_image = original_image
            rotation_matrix = None
            original_shape = (original_image.shape[1], original_image.shape[0])
        else:
            # 旋转图像
            rotated_image, rotation_matrix, original_shape = rotate_image(original_image, angle)
        
        # 保存旋转后的图像用于调试
        # cv2.imwrite(str(save_dir / f"{image_name}_rotated_{angle}.jpg"), rotated_image)
        
        # 检测
        temp_image_path = save_dir / f"temp_rotated_{angle}.jpg"
        cv2.imwrite(str(temp_image_path), rotated_image)
        
        inputs = {
            "IMAGE_PATH": str(temp_image_path),
            "TEXT_PROMPT": "extract every shipping label",
            "BOX_TRESHOLD": 0.01,
            "TEXT_TRESHOLD": 0.01
        }
        
        try:
            output = pipe(inputs)
            boxes = output["boxes"]
            
            # 如果进行了旋转，需要将boxes坐标转换回原始图像坐标系
            if angle != 0:
                boxes = rotate_boxes_back(boxes, rotation_matrix, original_shape, angle)
            
            all_boxes.extend(boxes)
            print(f"Angle {angle}: detected {len(boxes)} boxes")
            
        except Exception as e:
            print(f"Error processing angle {angle}: {e}")
        finally:
            # 删除临时文件
            if temp_image_path.exists():
                temp_image_path.unlink()
    
    # 去除重复的边界框
    if len(all_boxes) > 0:
        filtered_boxes = boxes_nms(all_boxes, iou_threshold=0.5)
        print(f"Total boxes before NMS: {len(all_boxes)}, after NMS: {len(filtered_boxes)}")
    else:
        filtered_boxes = all_boxes
        print("No boxes detected")
    
    # 保存标注图像（只保存原始图像的标注）
    inputs = {
        "IMAGE_PATH": str(image_path),
        "TEXT_PROMPT": "extract every shipping label",
        "BOX_TRESHOLD": 0.01,
        "TEXT_TRESHOLD": 0.01
    }
    try:
        output = pipe(inputs)
        cv2.imwrite(str(save_dir / f"{image_name}_annotated.jpg"), output["annotated_frame"])
    except Exception as e:
        print(f"Error generating annotated image: {e}")
    
    h, w = original_image.shape[:2]
    
    # 遍历每个检测框并保存
    saved_count = 0
    for i, box in enumerate(filtered_boxes):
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
        
        # 检查是否为有效框
        if x2 <= x1 or y2 <= y1:
            continue
        
        # 裁剪图像
        cropped_image = original_image[y1:y2, x1:x2]
        
        # 保存裁剪后的图像
        filename = save_dir / f"{image_name}_{saved_count}.jpg"
        print(f"Extracting box {i}, save to: {filename}")
        cv2.imwrite(str(filename), cropped_image)
        print(f"Saved {filename}")
        
        saved_count += 1

    print(f"Total {saved_count} boxes extracted and saved to '{save_dir}' directory")

if __name__ == "__main__":
    import sys
    image_dir = sys.argv[1]
    for image_path in Path(image_dir).glob("*.jpg"):
        print(f"Processing image: {image_path}")
        extract_shipping_labels_multi_angle(image_path)
        # break