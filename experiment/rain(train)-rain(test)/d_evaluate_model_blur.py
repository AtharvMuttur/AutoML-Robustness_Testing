import numpy as np
import tensorflow as tf
from prepare_data_blur import X_test, y_test

model = tf.keras.models.load_model("autokeras_plate_model_blur.h5")

# Predict
predictions = model.predict(X_test)

# Convert predictions to class indices
pred_labels = []

for i in range(len(predictions)):
    pred_labels.append(np.argmax(predictions[i], axis=1))

pred_labels = np.array(pred_labels).T  # shape: (num_samples, 10)

# Character Accuracy
char_accuracy = np.mean(pred_labels == y_test)
print("Character Accuracy:", char_accuracy)

# Full Plate Accuracy
full_plate_correct = np.all(pred_labels == y_test, axis=1)
full_plate_accuracy = np.mean(full_plate_correct)
print("Full Plate Accuracy:", full_plate_accuracy)
