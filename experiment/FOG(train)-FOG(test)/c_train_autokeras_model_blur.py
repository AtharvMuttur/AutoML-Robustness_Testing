import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from prepare_data_blur import X_train, y_train, X_val, y_val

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
    out = layers.Dense(NUM_CLASSES, activation="softmax", name=f"char_{i}")(x)
    outputs.append(out)

model = models.Model(inputs=base_model.input, outputs=outputs)

losses = {f"char_{i}": "sparse_categorical_crossentropy" for i in range(MAX_LEN)}
metrics = {f"char_{i}": ["accuracy"] for i in range(MAX_LEN)}

model.compile(
    optimizer="adam",
    loss=losses,
    metrics=metrics
)



# Split labels into 10 outputs
y_train_split = [y_train[:, i] for i in range(MAX_LEN)]
y_val_split = [y_val[:, i] for i in range(MAX_LEN)]

model.fit(
    X_train,
    y_train_split,
    validation_data=(X_val, y_val_split),
    epochs=5,
    batch_size=16
)

model.save("autokeras_plate_model_blur.h5")

print("Model training completed!")
