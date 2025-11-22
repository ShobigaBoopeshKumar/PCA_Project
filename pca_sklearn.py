from sklearn.decomposition import PCA
import numpy as np

def pca_sklearn_wrapper(X, n_components=2):
    pca = PCA(n_components=n_components, random_state=42)
    Xs = (X - np.mean(X, axis=0)) / np.std(X, axis=0, ddof=1)
    X_proj = pca.fit_transform(Xs)
    return {
        'X_projected': X_proj,
        'explained_variance_ratio': pca.explained_variance_ratio_,
        'components': pca.components_,
        'explained_variance': pca.explained_variance_
    }
