import cv2
import pyrootutils
ROOT = pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
import numpy as np
from modelscope.pipelines import pipeline
from modelscope.hub.snapshot_download import snapshot_download
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
from pathlib import Path
import uuid
from loguru import logger
import shutil
import base64

from typing import List
from config import save_dir,temp_dir
from services.ocr import do_ocr

# 下载模型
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
    iou = inter_area /min(area1, area2)
    # iou = inter_area / (area1 + area2 - inter_area)
    return iou
def image_to_base64(image_array: np.ndarray) -> str:
    """将图像数组转换为base64编码"""
    _, buffer = cv2.imencode('.jpg', image_array)
    jpg_as_text = base64.b64encode(buffer).decode('utf-8')
    return jpg_as_text
async def extract_shipping_labels(image_path: str, file_name: str):
    """提取快递标签的主要函数"""
    # 生成唯一的处理ID
    process_id = str(uuid.uuid4())
    
    # 创建翻转图像路径
    flipped_process_id = f"{process_id}_flipped"
    flipped_image_path = temp_dir / f"{file_name}_{flipped_process_id}.jpg"
    logger.debug(f"orig image path: {image_path} flipped image path: {flipped_image_path}")
    try:
        # 使用ffmpeg对图像进行垂直翻转
        import subprocess
        result = subprocess.run([
            'ffmpeg', '-i', str(image_path), '-vf', 'vflip', 
            str(flipped_image_path), '-y'
        ], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg error: {e.stderr}")
        raise Exception(f"FFmpeg image flipping failed: {e.stderr}")
    except FileNotFoundError:
        raise Exception("FFmpeg is not installed or not in system PATH")
    # 处理原始图像
    inputs_original = {
        "IMAGE_PATH": str(image_path),
        "TEXT_PROMPT": "every EMS standard express waybill",
        "BOX_TRESHOLD": 0.15,
        "TEXT_TRESHOLD": 0.15
    }
    
    try:
        output_original = pipe(inputs_original)
    except Exception as e:
        raise Exception(status_code=500, detail=f"Model inference failed on original image: {str(e)}")

    # 处理翻转图像
    inputs_flipped = {
        "IMAGE_PATH": str(flipped_image_path),
        "TEXT_PROMPT": "every EMS standard express waybill",
        "BOX_TRESHOLD": 0.15,
        "TEXT_TRESHOLD": 0.15
    }
    
    try:
        output_flipped = pipe(inputs_flipped)
    except Exception as e:
        raise Exception(status_code=500, detail=f"Model inference failed on flipped image: {str(e)}")

    # 保存标注图像
    annotated_flipped_image_path = str(save_dir / f"{file_name}_{process_id}_flipped_annotated.jpg")
    cv2.imwrite(annotated_flipped_image_path, output_flipped["annotated_frame"])
    annotated_image_path = str(save_dir / f"{file_name}_{process_id}_annotated.jpg")
    cv2.imwrite(annotated_image_path, output_original["annotated_frame"])

    # 从原始图像中获取信息
    original_image = cv2.imread(str(image_path))
    if original_image is None:
        raise Exception(status_code=400, detail="Invalid image file")
        
    h, w = original_image.shape[:2]
    orig_area = h * w

    # 获取原始图像检测框
    boxes_original = output_original["boxes"]
    
    # 获取翻转图像检测框并还原坐标
    boxes_flipped = output_flipped["boxes"]
    boxes_flipped_restored = []
    
    # 还原翻转图像中的框坐标（垂直翻转后y坐标需要转换）
    for box in boxes_flipped:
        x_center, y_center, width, height = box
        # 垂直翻转后，y坐标需要转换
        y_center_restored = 1.0 - y_center
        boxes_flipped_restored.append([x_center, y_center_restored, width, height])
    
    # 合并两个检测结果
    boxes_combined = np.concatenate([boxes_original, boxes_flipped_restored], axis=0)
    
    # 存储已保存的边界框，用于后续的IoU比较
    saved_boxes = []
    saved_count = 0
    extracted_files = []
    saved_box_files = []  # 存储已保存的文件路径，用于可能的删除操作

    # 遍历每个检测框并保存
    for i, box in enumerate(boxes_combined):
        # 将归一化的坐标转换为像素坐标
        x_center, y_center, width, height = box
        x1 = int((x_center - width/2) * w)
        y1 = int((y_center - height/2) * h)
        x2 = int((x_center + width/2) * w)
        y2 = int((y_center + height/2) * h)
        box_width = x2 - x1
        box_height = y2 - y1

        box_area = box_width * box_height
        
        # 忽略过大尺寸的框
        if box_area > 0.5 * orig_area:
            continue
        if box_area < 450*750:
            continue
        
        # 确保坐标在图像范围内
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        # 构造当前边界框
        current_box = [x1, y1, x2, y2]
        current_box_area = box_area
        
        # 检查当前框是否与已保存的框有较大的IoU
        overlap_index = -1
        for idx, saved_box in enumerate(saved_boxes):
            saved_box_path = saved_box.get('box_path')
            iou = calculate_iou(current_box, saved_box.get('box'))
            logger.debug(f"Current box: {current_box}, saved box: {saved_box_path}, IoU: {iou}")
            if iou > 0.7:
                overlap_index = idx
                break
        
        # 如果IoU过大，则比较面积，保留较小的
        if overlap_index != -1:
            # 获取已保存框的信息
            existing_box = saved_boxes[overlap_index]
            existing_box_area = (existing_box['box'][2] - existing_box['box'][0]) * \
                               (existing_box['box'][3] - existing_box['box'][1])
            
            logger.debug(f"Overlap detected. Current area: {current_box_area}, Existing area: {existing_box_area}")
            
            # 如果当前框面积更大，则替换已保存的框
            if current_box_area < existing_box_area:
                logger.debug(f"Replacing larger box with smaller one")
                
                # 删除已保存的较大文件
                existing_file_path = saved_box_files[overlap_index]
                if existing_file_path.exists():
                    existing_file_path.unlink()
                
                # 裁剪并保存当前图像
                cropped_image = original_image[y1:y2, x1:x2]
                saved_box_path = save_dir / f"{file_name}_{process_id}_{saved_count}.jpg"
                cv2.imwrite(str(saved_box_path), cropped_image)

                image_base64 = image_to_base64(cropped_image)
                
                # 更新记录
                saved_boxes[overlap_index] = dict(box=current_box, box_path=saved_box_path)
                saved_box_files[overlap_index] = saved_box_path
                extracted_files[overlap_index] = {
                    "filename": f"{file_name}_{process_id}_{saved_count}.jpg",
                    "content": image_base64
                }
            # 如果当前框面积更大，则跳过
            else:
                logger.debug(f"Skipping larger box")
        else:
            # 没有重叠，正常保存
            # 裁剪图像
            cropped_image = original_image[y1:y2, x1:x2]
            
            # 保存裁剪后的图像
            saved_box_path = save_dir / f"{file_name}_{process_id}_{saved_count}.jpg"
            cv2.imwrite(str(saved_box_path), cropped_image)

            image_base64 = image_to_base64(cropped_image)
            extracted_files.append({
                "filename": f"{file_name}_{process_id}_{saved_count}.jpg",
                "content": image_base64
            })
            
            # 记录保存的文件
            saved_boxes.append(dict(box=current_box, box_path=saved_box_path))
            saved_box_files.append(saved_box_path)
            saved_count += 1

    # 清理临时翻转图像
    if flipped_image_path.exists():
        flipped_image_path.unlink()
    if Path(image_path).exists():
        Path(image_path).unlink()

    
    return {
        "extracted_labels": extracted_files,
        "count": len(extracted_files)  # 使用实际保存的数量
    }

def extract_shipping_labels_old(image_path: str, file_name: str):
    """提取快递标签的主要函数"""
    # 生成唯一的处理ID
    process_id = str(uuid.uuid4())
    
    # 创建翻转图像路径
    flipped_process_id = f"{process_id}_flipped"
    flipped_image_path = temp_dir / f"{file_name}_{flipped_process_id}.jpg"
    logger.debug(f"orig image path: {image_path} flipped image path: {flipped_image_path}")
    try:
        # 使用ffmpeg对图像进行垂直翻转
        import subprocess
        result = subprocess.run([
            'ffmpeg', '-i', str(image_path), '-vf', 'vflip', 
            str(flipped_image_path), '-y'
        ], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg error: {e.stderr}")
        raise Exception(f"FFmpeg image flipping failed: {e.stderr}")
    except FileNotFoundError:
        raise Exception("FFmpeg is not installed or not in system PATH")
    # 处理原始图像
    inputs_original = {
        "IMAGE_PATH": str(image_path),
        "TEXT_PROMPT": "every EMS standard express waybill",
        "BOX_TRESHOLD": 0.15,
        "TEXT_TRESHOLD": 0.15
    }
    
    try:
        output_original = pipe(inputs_original)
    except Exception as e:
        raise Exception(status_code=500, detail=f"Model inference failed on original image: {str(e)}")

    # 处理翻转图像
    inputs_flipped = {
        "IMAGE_PATH": str(flipped_image_path),
        "TEXT_PROMPT": "every EMS standard express waybill",
        "BOX_TRESHOLD": 0.15,
        "TEXT_TRESHOLD": 0.15
    }
    
    try:
        output_flipped = pipe(inputs_flipped)
    except Exception as e:
        raise Exception(status_code=500, detail=f"Model inference failed on flipped image: {str(e)}")

    # 保存标注图像
    annotated_flipped_image_path = str(save_dir / f"{file_name}_{process_id}_flipped_annotated.jpg")
    cv2.imwrite(annotated_flipped_image_path, output_flipped["annotated_frame"])
    annotated_image_path = str(save_dir / f"{file_name}_{process_id}_annotated.jpg")
    cv2.imwrite(annotated_image_path, output_original["annotated_frame"])

    # 从原始图像中获取信息
    original_image = cv2.imread(str(image_path))
    if original_image is None:
        raise Exception(status_code=400, detail="Invalid image file")
        
    h, w = original_image.shape[:2]
    orig_area = h * w

    # 获取原始图像检测框
    boxes_original = output_original["boxes"]
    
    # 获取翻转图像检测框并还原坐标
    boxes_flipped = output_flipped["boxes"]
    boxes_flipped_restored = []
    
    # 还原翻转图像中的框坐标（垂直翻转后y坐标需要转换）
    for box in boxes_flipped:
        x_center, y_center, width, height = box
        # 垂直翻转后，y坐标需要转换
        y_center_restored = 1.0 - y_center
        boxes_flipped_restored.append([x_center, y_center_restored, width, height])
    
    # 合并两个检测结果
    boxes_combined = np.concatenate([boxes_original, boxes_flipped_restored], axis=0)
    
    # 存储已保存的边界框，用于后续的IoU比较
    saved_boxes = []
    saved_count = 0
    extracted_files = []

    # 遍历每个检测框并保存
    for i, box in enumerate(boxes_combined):
        # 将归一化的坐标转换为像素坐标
        x_center, y_center, width, height = box
        x1 = int((x_center - width/2) * w)
        y1 = int((y_center - height/2) * h)
        x2 = int((x_center + width/2) * w)
        y2 = int((y_center + height/2) * h)
        box_width = x2 - x1
        box_height = y2 - y1

        box_area = box_width * box_height
        
        # 忽略过大尺寸的框
        if box_area > 0.5 * orig_area:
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
            saved_box_path = saved_box.get('box_path')
            iou = calculate_iou(current_box, saved_box.get('box'))
            logger.debug(f"Current box: {current_box}, saved box: {saved_box_path}, IoU: {iou}")
            if iou > 0.9:
                should_skip = True
                #save the one with small area to overwrite the larger one 
                break
        
        # 如果IoU过大，则跳过当前框
        if should_skip:
            print(f"Skipping box {i} due to high IoU with previously saved boxes")
            continue
        
        # 裁剪图像
        cropped_image = original_image[y1:y2, x1:x2]
        
        # 保存裁剪后的图像
        saved_box_path = save_dir / f"{file_name}_{process_id}_{saved_count}.jpg"
        cv2.imwrite(str(saved_box_path), cropped_image)

        image_base64 = image_to_base64(cropped_image)
        extracted_files.append({
            "filename": f"{file_name}_{process_id}_{saved_count}.jpg",
            "content": image_base64
        })
        
        # 记录保存的文件
        saved_count += 1
        saved_boxes.append(dict(box=current_box, box_path=saved_box_path))

    # 清理临时翻转图像
    if flipped_image_path.exists():
        flipped_image_path.unlink()
    
    return {
        # "annotated_image": {
        #     "filename": f"{file_name}_{process_id}_annotated.jpg",
        # },
        "extracted_labels": extracted_files,
        "count": saved_count
    }


if __name__ == "__main__":
    import sys
    image_path = Path(sys.argv[1])
    result = extract_shipping_labels(image_path=image_path,file_name=image_path.stem)
    print(result)