from ultralytics import YOLO
import os
DATASET_PATH = r"C:\Users\Haryksh Upadhyay\OneDrive\Desktop\Computer vision\Small Object dataset\dataset"
yaml_path = os.path.join(DATASET_PATH, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(f"""
path: {DATASET_PATH.replace("\\", "/")}
train: images/train
val: images/val
names:
  0: object
""")
print("data.yaml created at:", yaml_path)
model = YOLO("yolov8n.pt")
model.train(
    data=yaml_path,
    epochs=10,
    imgsz=640,
    batch=8,
    device="cpu"
)