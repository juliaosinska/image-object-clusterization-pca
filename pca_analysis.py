import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

NOT_FEATURES = ["id", "file", "category", "cluster"]

# WŁASNE: preparing PCA input - feature selection, validation, standardization z = (x - mean) / std
def prepare_features(df, selected_features):
    # 1. at least 3 descriptors
    if len(selected_features) < 3:
        raise ValueError("At least 3 descriptors must be selected for PCA.")
    
    # 2. only descriptors that really are in the table
    for feature in selected_features:
        if feature not in df.columns or feature in NOT_FEATURES:
            raise ValueError(f"Selected feature '{feature}' is not present in the feature table.")
    
    # 3. values of the chosen columns (N x number of features), as float
    X = df[selected_features].to_numpy(dtype=float)

    # 4. check for nan / inf
    if np.isfinite(X).all() == False:
        raise ValueError("The feature table contains NaN or infinite values.")
    
    # 5. mean and standard deviation of every column
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
        
    # 6. check for constant columns
    if (std == 0).any():
        raise ValueError("At least one selected feature is constant (std = 0).")

    # 7. standardization
    Z = (X - mean) / std

    return Z

# WŁASNE: reduction of the standardized features to two principal components
def perform_pca(Z):
    # 1. PCA object with 2 components
    pca = PCA(n_components=2)
    
    # 2. scores: PC1 and PC2 of every object (N x 2)
    scores = pca.fit_transform(Z)
    
    # 3. share of the variance explained by PC1 and PC2 (2 values)
    variance_ratio = pca.explained_variance_ratio_
    
    # 4. loadings: weight of every feature in PC1 and PC2 (2 x number of features)
    loadings = pca.components_.T

    return scores, variance_ratio, loadings

# WŁASNE: table of the PCA results - one row per object
def build_pca_table(df, scores):
    return pd.DataFrame({
        "id": df["id"],
        "file": df["file"],
        "category": df["category"],
        "PC1": scores[:, 0],
        "PC2": scores[:, 1],
    })