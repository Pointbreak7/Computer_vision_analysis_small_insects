import scipy.io
import cv2
img_path = r"C:\Users\Haryksh Upadhyay\OneDrive\Desktop\Computer vision\Small Object dataset\train\fish\img\fish001.jpg"
mat_path = r"C:\Users\Haryksh Upadhyay\OneDrive\Desktop\Computer vision\Small Object dataset\train\fish\gt-dots\bbox_all_001.mat"
img = cv2.imread(img_path)
print("Image shape:", img.shape)
data = scipy.io.loadmat(mat_path)
print("\nMAT KEYS:")
for k in data:
    print(k)
print("\nACTUAL DATA:")
for k in data:
    if not k.startswith("__"):
        print(k, data[k])