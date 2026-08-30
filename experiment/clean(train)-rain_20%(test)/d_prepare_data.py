import pandas as pd
import numpy as np
import cv2
import os
import ast

# Paths
base_path = r"C:\Users\pratik\Desktop\Automl\blur_20%"
image_folder = r"C:\Users\pratik\Desktop\Automl\google_images"

IMG_SIZE = 128

# 🔧 Blur function (20% degradation simulation)
def apply_blur(img):
    small = cv2.resize(img, (int(IMG_SIZE * 0.8), int(IMG_SIZE * 0.8)))
    return cv2.resize(small, (IMG_SIZE, IMG_SIZE))

# 🔧 Data loader
def load_data(csv_file, blur=False):
    df = pd.read_csv(csv_file)
    
    images = []
    labels = []
    
    for index, row in df.iterrows():
        img_path = os.path.join(image_folder, row["image"])
        
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # ✅ Apply blur only if flag is True
        if blur:
            img = apply_blur(img)

        img = img / 255.0  # normalize
        
        images.append(img)
        
        # safer than eval
        encoded = ast.literal_eval(row["encoded"])
        labels.append(encoded)
    
    return np.array(images), np.array(labels)


# 🔥 Load datasets
X_train, y_train = load_data(os.path.join(base_path, "train.csv"))
X_val, y_val = load_data(os.path.join(base_path, "val.csv"))

# ✅ Blur ONLY for test set
X_test, y_test = load_data(os.path.join(base_path, "test.csv"), blur=True)


# 📊 Output shapes
print("Train shape:", X_train.shape, y_train.shape)
print("Validation shape:", X_val.shape, y_val.shape)
print("Test shape (blurred):", X_test.shape, y_test.shape)

