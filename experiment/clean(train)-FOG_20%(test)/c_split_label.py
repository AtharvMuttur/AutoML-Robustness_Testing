import pandas as pd
from sklearn.model_selection import train_test_split

# Load encoded labels (UPDATED PATH)
input_path = r"C:\Users\pratik\Desktop\Automl\blur_20%\blur_20%_encoded_labels.csv"
df = pd.read_csv(input_path)

# First split: train (70%) and temp (30%)
train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)

# Second split: validation (15%) and test (15%)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

# Save splits (same folder)
base_path = r"C:\Users\pratik\Desktop\Automl\blur_20%"

train_df.to_csv(f"{base_path}\\train.csv", index=False)
val_df.to_csv(f"{base_path}\\val.csv", index=False)
test_df.to_csv(f"{base_path}\\test.csv", index=False)

print("✅ Train size:", len(train_df))
print("✅ Validation size:", len(val_df))
print("✅ Test size:", len(test_df))