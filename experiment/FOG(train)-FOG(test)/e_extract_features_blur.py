import numpy as np
import tensorflow as tf
from prepare_data_blur import X_train, X_val, X_test

# Load pretrained MobileNet
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(128,128,3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# Global pooling to get feature vector
model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D()
])

print("Extracting train features...")
train_features = model.predict(X_train)

print("Extracting validation features...")
val_features = model.predict(X_val)

print("Extracting test features...")
test_features = model.predict(X_test)

# Save features
np.save("train_features_blur.npy", train_features)
np.save("val_features_blur.npy", val_features)
np.save("test_features_blur.npy", test_features)

print("Feature extraction complete!")
print("Feature shape:", train_features.shape)
