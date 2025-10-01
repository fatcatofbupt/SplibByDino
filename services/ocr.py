import sys
import pyrootutils
ROOT = pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
import base64
import requests
import asyncio
import json
import aiohttp
from config import g_ocr_api
from loguru import logger
async def image_to_base64(file_path):
    """将图片文件异步转换为 base64 字符串"""
    try:
        loop = asyncio.get_event_loop()
        with open(file_path, "rb") as image_file:
            image_data = await loop.run_in_executor(None, image_file.read)
            return base64.b64encode(image_data).decode('utf-8')
    except FileNotFoundError:
        logger.debug(f"错误：文件 {file_path} 未找到")
        sys.exit(1)
    except Exception as e:
        logger.debug(f"读取文件错误：{str(e)}")
async def send_ocr_request(image_b64):
    """发送异步 OCR 请求并返回结果"""
    url = g_ocr_api
    payload = {
        "images": [image_b64]
    }
    
    headers = {
        "Content-Type": "application/json"
    }
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers) as response:
                response.raise_for_status()
                return await response.json()
    except aiohttp.ClientError as e:
        logger.debug(f"API 请求失败：{str(e)}")

async def do_ocr(image_path:str):
    # 使用异步文件读取
    image_b64 = await image_to_base64(image_path)
    
    # 发送异步 OCR 请求
    result = await send_ocr_request(image_b64)
    return result
    logger.debug("OCR 识别结果：")
    logger.debug(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    # 检查参数数量
    if len(sys.argv) != 2:
        logger.debug(f"用法: python {sys.argv[0]} <图片路径>")
        sys.exit(1)
    
    # 获取图片路径
    image_path = sys.argv[1]
    result = asyncio.run(do_ocr(image_path))
    for x in result.get('results'):
        for line in x:
            print(line.get('text'), end='')
    