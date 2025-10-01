g_ocr_api="http://115.190.111.23:32480/predict/ocr_system"
from pathlib import Path

save_dir = Path("./output")
save_dir.mkdir(parents=True, exist_ok=True)
temp_dir = Path("./temp")
temp_dir.mkdir(parents=True, exist_ok=True)