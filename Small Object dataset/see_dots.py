import os

path = r"C:\Users\Haryksh Upadhyay\OneDrive\Desktop\Computer vision\Small Object dataset\train\fish\gt-dots"

print("FILES INSIDE gt-dots:\n")

for f in os.listdir(path):
    print(f)