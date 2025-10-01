# test_client.py
import requests
import os
from pathlib import Path
import sys 
import base64
def test_extract_labels(api_url: str = "http://localhost:32481", image_path: str = "test_image.jpg"):
    """
    测试提取快递标签的API
    
    Args:
        api_url: API服务地址
        image_path: 要测试的图像文件路径
    """
    
    # 检查图像文件是否存在
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found")
        return
    
    # 准备请求
    url = f"{api_url}/extract_labels/"
    stem = Path(image_path).stem
    try:
        # 打开图像文件并发送请求
        with open(image_path, "rb") as image_file:
            files = {"file": image_file}
            response = requests.post(url, files=files)
        
        # 检查响应状态
        if response.status_code == 200:
            result = response.json()
            for i, label in enumerate(result["extracted_labels"]):
                img_data = base64.b64decode(label["content"])
                with open(f"./test/output/{stem}_{i}.jpg", "wb") as f:
                    f.write(img_data)
        else:
            print(f"API调用失败，状态码: {response.status_code}")
            print(f"错误信息: {response.text}")
            
    except Exception as e:
        print(f"请求过程中发生错误: {str(e)}")


if __name__ == "__main__":
    image_path = sys.argv[1]    

    # 测试单个图像
    test_extract_labels(image_path=image_path)
    
    # 如果要测试多个图像，取消下面的注释
    # test_with_multiple_images(image_dir="./test_images")