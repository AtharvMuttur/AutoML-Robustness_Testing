import pandas as pd
import numpy as np
import cv2
import os

# Path to images
image_folder = r"C:\Users\pratik\Desktop\Automl\blur20"

IMG_SIZE = 128

def load_data(csv_file):
    df = pd.read_csv(csv_file)
    
    images = []
    labels = []
    
    for index, row in df.iterrows():
        img_path = os.path.join(image_folder, row["image"])
        
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0  # normalize
        
        images.append(img)
        
        # Convert string list back to real list
        encoded = eval(row["encoded"])
        labels.append(encoded)
    
    return np.array(images), np.array(labels)

X_train, y_train = load_data("train.csv")
X_val, y_val = load_data("val.csv")
X_test, y_test = load_data("test.csv")

print("Train shape:", X_train.shape, y_train.shape)
print("Validation shape:", X_val.shape, y_val.shape)
print("Test shape:", X_test.shape, y_test.shape)
