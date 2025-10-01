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
    "IMAGE_PATH":image_path,
    # "TEXT_PROMPT":
    # "EMS的快递信封",
    "TEXT_PROMPT": "extract every shipping label",
    # "TEXT_PROMPT": "extract every  envelope",

    "BOX_TRESHOLD":0.15,
    "TEXT_TRESHOLD":0.15
}
output = pipe(inputs)
print(output)
cv2.imwrite("annotated_image.jpg", output["annotated_frame"])
