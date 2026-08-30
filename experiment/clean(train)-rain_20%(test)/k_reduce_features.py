import numpy as np
from sklearn.decomposition import PCA

# ✅ Updated feature filenames
X_train = np.load("blur20_train_features.npy")
X_test = np.load("blur20_test_features.npy")

print("Original shape:", X_train.shape)

# Apply PCA
pca = PCA(n_components=100, random_state=42)

X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print("Reduced shape:", X_train_pca.shape)

# ✅ Updated output filenames
np.save("blur20_train_features_pca.npy", X_train_pca)
np.save("blur20_test_features_pca.npy", X_test_pca)

print("PCA feature reduction complete.")