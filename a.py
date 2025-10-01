import cv2
from modelscope.pipelines import pipeline
from modelscope.hub.snapshot_download import snapshot_download
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

model_dir = snapshot_download('AI-ModelScope/GroundingDINO')
import sys
image_path = sys.argv[1]
pipe = pipeline('grounding-dino-task', model=model_dir)

inputs = {
    "IMAGE_PATH": image_path,
    "TEXT_PROMPT": "找出所有中国邮政EMS信封（特征：白色背景+绿色徽标，黑字'中国邮政'）",
    "BOX_TRESHOLD": 0.35,
    "TEXT_TRESHOLD": 0.25
}

# 添加图像提示（如果提供）
if len(sys.argv) > 2:
    inputs["IMAGE_PROMPT_PATH"] = sys.argv[2]

output = pipe(inputs)
print(output)
cv2.imwrite("annotated_image.jpg", output["annotated_frame"])