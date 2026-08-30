import numpy as np
from sklearn.decomposition import PCA

# Load original features
X_train = np.load("train_features_blur.npy")
X_test = np.load("test_features_blur.npy")

print("Original shape:", X_train.shape)

# Apply PCA
pca = PCA(n_components=100, random_state=42)

X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print("Reduced shape:", X_train_pca.shape)

# Save reduced features
np.save("train_features_pca_blur.npy", X_train_pca)
np.save("test_features_pca_blur.npy", X_test_pca)

print("PCA feature reduction complete.")