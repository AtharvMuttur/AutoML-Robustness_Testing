import numpy as np
import pandas as pd
from tpot import TPOTClassifier
from sklearn.metrics import accuracy_score

# Load features
X_train = np.load("train_features_blur.npy")
X_test = np.load("test_features_blur.npy")

# Load labels
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

y_train_full = np.array([eval(x) for x in train_df["encoded"]])
y_test_full = np.array([eval(x) for x in test_df["encoded"]])

MAX_LEN = 10
char_accuracies = []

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

print("\nAverage Character Accuracy:", np.mean(char_accuracies))
