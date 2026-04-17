import scipy.io
import os
mat_path = r"C:\Users\Haryksh Upadhyay\OneDrive\Desktop\Computer vision\Small Object dataset\train\fish\gt-bbox\bbox_all_001.mat"
data = scipy.io.loadmat(mat_path)
print("FULL CONTENT:\n")
for key in data:
    print(f"\nKEY: {key}")
    print(type(data[key]))
    print(data[key])