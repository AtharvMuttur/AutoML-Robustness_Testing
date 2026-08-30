import os
import cv2

RAW_DIR = r"C:\Users\pratik\Desktop\Automl\google_images"
OUTPUT_DIR = r"C:\Users\pratik\Desktop\Automl\blur20"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 20% blur (moderate blur)
KERNEL_SIZE = (7, 7)

count = 0

for filename in os.listdir(RAW_DIR):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(RAW_DIR, filename)
        img = cv2.imread(img_path)

        if img is None:
            continue

        blurred = cv2.GaussianBlur(img, KERNEL_SIZE, 0)

        output_path = os.path.join(OUTPUT_DIR, filename)
        cv2.imwrite(output_path, blurred)

        count += 1

print(f"20% Blur applied to {count} images.")
