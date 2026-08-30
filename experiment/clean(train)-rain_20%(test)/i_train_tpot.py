import numpy as np
import pandas as pd
from tpot import TPOTClassifier
from sklearn.metrics import accuracy_score

# ✅ Updated feature filenames
X_train = np.load("blur20_train_features.npy")
X_test = np.load("blur20_test_features.npy")

# Load labels
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

y_train_full = np.array([eval(x) for x in train_df["encoded"]])
y_test_full = np.array([eval(x) for x in test_df["encoded"]])

MAX_LEN = 10
char_accuracies = []

# To store predictions of all characters
all_predictions = []

for i in range(MAX_LEN):
    print("\nTraining TPOT for character position", i)

    y_train = y_train_full[:, i]
    y_test = y_test_full[:, i]

    tpot = TPOTClassifier(
        generations=2,
        population_size=5,
        verbosity=2,
        random_state=42,
        n_jobs=1,
        cv=3
    )

    tpot.fit(X_train, y_train)

    preds = tpot.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print("Test Accuracy for char", i, ":", acc)

    char_accuracies.append(acc)
    all_predictions.append(preds)

# Convert predictions to shape (num_samples, 10)
all_predictions = np.array(all_predictions).T

# Character Accuracy
avg_char_acc = np.mean(char_accuracies)
print("\nAverage Character Accuracy:", avg_char_acc)

# Full Plate Accuracy
full_plate_correct = np.all(all_predictions == y_test_full, axis=1)
full_plate_accuracy = np.mean(full_plate_correct)

print("Full Plate Accuracy:", full_plate_accuracy)