import pandas as pd
import string
import os

# Full path to input CSV
input_path = r"C:\Users\pratik\Desktop\Automl\blur_20%\blur_20%_label.csv"

# Load CSV
df = pd.read_csv(input_path)

# Create character dictionary
characters = list(string.ascii_uppercase) + list(string.digits)
char_to_index = {char: idx for idx, char in enumerate(characters)}
char_to_index["PAD"] = 36

MAX_LEN = 10

def encode_plate(plate):
    plate = plate.upper()
    encoded = []
    
    for char in plate:
        if char in char_to_index:
            encoded.append(char_to_index[char])
    
    # Pad if shorter than 10
    while len(encoded) < MAX_LEN:
        encoded.append(char_to_index["PAD"])
    
    return encoded[:MAX_LEN]

# Apply encoding
df["encoded"] = df["plate"].apply(encode_plate)

# Save in SAME folder
output_path = r"C:\Users\pratik\Desktop\Automl\blur_20%\blur_20%_encoded_labels.csv"
df.to_csv(output_path, index=False)

print("✅ Encoding completed!")
print("Saved at:", output_path)
print(df.head())