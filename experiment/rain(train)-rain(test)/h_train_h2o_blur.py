import numpy as np
import pandas as pd
import h2o
from h2o.automl import H2OAutoML

# Start H2O
h2o.init(max_mem_size="2G")

# Load features
X_train = np.load("train_features_pca_blur.npy")
X_test = np.load("test_features_pca_blur.npy")

# Load labels
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

y_train_full = np.array([eval(x) for x in train_df["encoded"]])
y_test_full = np.array([eval(x) for x in test_df["encoded"]])

MAX_LEN = 10
char_accuracies = []
all_predictions = []

for i in range(MAX_LEN):
    print("\n==============================")
    print("Training H2O for character position", i)
    print("==============================")

    y_train = y_train_full[:, i]
    y_test = y_test_full[:, i]

    # Create pandas DataFrame
    train_data = pd.DataFrame(X_train)
    train_data["target"] = y_train

    test_data = pd.DataFrame(X_test)
    test_data["target"] = y_test

    # Convert to H2O Frame
    train_h2o = h2o.H2OFrame(train_data)
    test_h2o = h2o.H2OFrame(test_data)

    # Convert target to categorical
    train_h2o["target"] = train_h2o["target"].asfactor()
    test_h2o["target"] = test_h2o["target"].asfactor()

    # Configure AutoML (simplified for small dataset)
    aml = H2OAutoML(
        max_models=10,
        seed=42,
        max_runtime_secs=600,
        exclude_algos=["DeepLearning", "StackedEnsemble", "XGBoost"]
    )

    # Train model
    aml.train(
        y="target",
        training_frame=train_h2o
    )

    # Safety check
    if aml.leader is None:
        print("No model built for char", i)
        continue

    # Predict
    preds = aml.leader.predict(test_h2o)
    preds_df = preds.as_data_frame()

    pred_labels = preds_df["predict"].astype(int).values

    # Character accuracy
    acc = np.mean(pred_labels == y_test)
    print("Test Accuracy for char", i, ":", acc)

    char_accuracies.append(acc)
    all_predictions.append(pred_labels)

# If at least one character model worked
if len(all_predictions) > 0:

    all_predictions = np.array(all_predictions).T

    # Character Accuracy
    char_acc = np.mean(all_predictions == y_test_full[:, :len(all_predictions[0])])
    print("\nAverage Character Accuracy:", char_acc)

    # Full Plate Accuracy
    full_correct = np.all(all_predictions == y_test_full[:, :len(all_predictions[0])], axis=1)
    full_plate_acc = np.mean(full_correct)

    print("Full Plate Accuracy:", full_plate_acc)

else:
    print("No models were successfully trained.")

# Shutdown H2O
h2o.shutdown(prompt=False)
