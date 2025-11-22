import numpy as np

def standardize(X):
    """Z-score standardization"""
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0, ddof=1)
    Xs = (X - mu) / sigma
    return Xs, mu, sigma

def compute_covariance(Xs):
    """Compute covariance matrix (features x features)"""
    n = Xs.shape[0]
    return (Xs.T @ Xs) / (n - 1)

def pca_numpy(X, n_components=2):
    """Perform PCA using NumPy: returns projected data, eigenvalues, eigenvectors, explained variance ratio"""
    Xs, mu, sigma = standardize(X)
    cov = compute_covariance(Xs)
    eigvals, eigvecs = np.linalg.eig(cov)
    # Sort by descending eigenvalue
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx].real
    eigvecs = eigvecs[:, idx].real
    total = eigvals.sum()
    explained_variance_ratio = eigvals / total
    components = eigvecs[:, :n_components]
    X_projected = Xs @ components
    return {
        'X_projected': X_projected,
        'eigvals': eigvals,
        'eigvecs': eigvecs,
        'explained_variance_ratio': explained_variance_ratio,
        'mean': mu,
        'std': sigma,
        'cov': cov
    }
