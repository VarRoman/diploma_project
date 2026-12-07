from pathlib import Path

import albumentations as A

# import optuna as opt
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / 'data' / 'main_data.yaml'
BASE_WEIGHTS = ROOT / 'parsing_datasets_scripts' / 'yolo26m.pt'

main_model = YOLO(str(BASE_WEIGHTS))

custom_transforms = [
    A.MotionBlur(blur_limit=(7, 15), p=0.4),
    A.GaussNoise(std_range=(0.01, 0.05), p=0.2),
    A.CLAHE(clip_limit=4.0, p=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.25,
                               contrast_limit=0.25, p=0.4),
    A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=30,
                         val_shift_limit=20, p=0.3),
]

main_model.train(data=str(DATA_YAML),
                 epochs=100, device='0', imgsz=640,
                 augmentations=custom_transforms, patience=20)

metrics = main_model.val(data=str(DATA_YAML), imgsz=640)

print(f"mAP50: {metrics.box.map50}")
print(f"mAP50-95: {metrics.box.map}")