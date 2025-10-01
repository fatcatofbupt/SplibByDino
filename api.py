import cv2
import pyrootutils
ROOT = pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
import numpy as np
from modelscope.pipelines import pipeline
from modelscope.hub.snapshot_download import snapshot_download
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import uuid
from loguru import logger
import shutil
import base64

from typing import List
from services.segment import extract_shipping_labels
# 初始化FastAPI应用
app = FastAPI(title="Shipping Label Extractor", 
              description="Extract shipping labels from images using GroundingDINO")

from config import save_dir,temp_dir


@app.post("/extract_labels/", 
          summary="Extract shipping labels from image",
          description="Upload an image and extract all shipping labels from it")
async def extract_labels(file: UploadFile = File(...)):
    """
    从上传的图像中提取快递标签
    
    - **file**: 上传的图像文件 (jpg, png等格式)
    """
    orig_name = Path(file.filename).stem
    file_extension = Path(file.filename).suffix
    logger.debug(f"!!!Got file {file.filename} {type(file.file)}")
    # 保存上传的文件，保留原始扩展名
    temp_file_path = temp_dir / f"{uuid.uuid4()}_{orig_name}{file_extension}"
    with temp_file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    result = await extract_shipping_labels(str(temp_file_path), file_name=orig_name)
    # if temp_file_path.exists():
    #     temp_file_path.unlink()
    return JSONResponse(content=result)

 
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=32481)