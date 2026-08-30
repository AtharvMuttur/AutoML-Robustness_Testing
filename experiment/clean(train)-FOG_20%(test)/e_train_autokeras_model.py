import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from prepare_data import X_train, y_train, X_val, y_val

NUM_CLASSES = 37
MAX_LEN = 10

# Base CNN (lightweight for laptop)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(128,128,3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False  # freeze for laptop

x = layers.GlobalAveragePooling2D()(base_model.output)

outputs = []

for i in range(MAX_LEN):
    out = layers.Dense(NUM_CLASSES, activation="softmax", name=f"blur20_char_{i}")(x)
    outputs.append(out)

model = models.Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Split labels into 10 outputs
y_train_split = [y_train[:, i] for i in range(MAX_LEN)]
y_val_split = [y_val[:, i] for i in range(MAX_LEN)]

model.fit(
    X_train,
    y_train_split,
    validation_data=(X_val, y_val_split),
    epochs=10,
    batch_size=16
)

# Updated model name
model.save("blur20_autokeras_plate_model.h5")

print("Model training completed!")