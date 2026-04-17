import os
import cv2
import shutil
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "dataset")
IMG_TRAIN = os.path.join(OUT, "images/train")
IMG_VAL = os.path.join(OUT, "images/val")
LBL_TRAIN = os.path.join(OUT, "labels/train")
LBL_VAL = os.path.join(OUT, "labels/val")
for p in [IMG_TRAIN, IMG_VAL, LBL_TRAIN, LBL_VAL]:
    os.makedirs(p, exist_ok=True)
def pixel_to_box(w, h, x, y, size=12):
    x1 = max(0, x - size//2)
    y1 = max(0, y - size//2)
    bw = size
    bh = size
    x_c = (x1 + bw/2) / w
    y_c = (y1 + bh/2) / h
    bw /= w
    bh /= h
    return x_c, y_c, bw, bh
def process(folder, img_dest, lbl_dest):
    for cls in os.listdir(folder):
        cls_path = os.path.join(folder, cls)
        if not os.path.isdir(cls_path):
            continue
        print(f"\ Processing: {cls}")
        img_folder = os.path.join(cls_path, "img")
        dot_folder = os.path.join(cls_path, "gt-dots")
        if not os.path.exists(img_folder) or not os.path.exists(dot_folder):
            print("Missing folders")
            continue
        for file in os.listdir(img_folder):
            if file.endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(img_folder, file)
                num = ''.join(filter(str.isdigit, file))
                dot_name = f"dots{num}.png"
                dot_path = os.path.join(dot_folder, dot_name)
                if not os.path.exists(dot_path):
                    print("No dot image:", file)
                    continue
                img = cv2.imread(img_path)
                dot_img = cv2.imread(dot_path, 0)
                if img is None or dot_img is None:
                    continue
                h, w = img.shape[:2]
                ys, xs = (dot_img > 0).nonzero()
                base_name = f"{cls}_{num}"
                shutil.copy(img_path, os.path.join(img_dest, base_name + ".jpg"))
                with open(os.path.join(lbl_dest, base_name + ".txt"), "w") as f:
                    for x, y in zip(xs, ys):
                        x_c, y_c, bw, bh = pixel_to_box(w, h, x, y)
                        f.write(f"0 {x_c} {y_c} {bw} {bh}\n")
process(os.path.join(BASE, "train"), IMG_TRAIN, LBL_TRAIN)
process(os.path.join(BASE, "test"), IMG_VAL, LBL_VAL)
print("\nCOMPLETE!")