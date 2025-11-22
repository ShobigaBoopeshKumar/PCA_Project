"""Main script to run PCA from scratch, compare to sklearn, save outputs and analysis."""
import numpy as np
from data_loader import load_iris
from pca_numpy import pca_numpy
from pca_sklearn import pca_sklearn_wrapper
from visualize import scatter_2d, scatter_3d
import json

def permutation_accuracy(y_true, y_pred):
    # Handle label permutation by checking best mapping
    from itertools import permutations
    labels = np.unique(y_true)
    best = 0
    for perm in permutations(labels):
        mapping = {labels[i]: perm[i] for i in range(len(labels))}
        mapped = np.vectorize(mapping.get)(y_pred)
        acc = np.mean(mapped == y_true)
        if acc > best:
            best = acc
    return best

def main():
    X, y, feature_names, target_names = load_iris()
    n_components = 2

    # Run numpy PCA
    res_np = pca_numpy(X, n_components=n_components)

    # Run sklearn PCA for comparison
    res_sk = pca_sklearn_wrapper(X, n_components=n_components)

    # Save projected data and explained variance
    np.save('proj_numpy.npy', res_np['X_projected'])
    np.save('proj_sklearn.npy', res_sk['X_projected'])

    # Save covariance and eigvals
    np.save('cov_matrix.npy', res_np['cov'])
    np.save('eigvals.npy', res_np['eigvals'])

    # Save plots
    scatter_2d(res_np['X_projected'], labels=y, title='PCA (NumPy) - Iris', save_path='pca_numpy_2d.png')
    scatter_2d(res_sk['X_projected'], labels=y, title='PCA (sklearn) - Iris', save_path='pca_sklearn_2d.png')

    # Analysis text
    analysis = []
    analysis.append('Explained variance ratio (NumPy): ' + str(np.round(res_np['explained_variance_ratio'][:n_components],4).tolist()))
    analysis.append('Explained variance ratio (sklearn): ' + str(np.round(res_sk['explained_variance_ratio'][:n_components],4).tolist()))
    analysis.append('Top-2 eigenvectors (NumPy):\n' + np.array2string(res_np['eigvecs'][:,:n_components], precision=4))
    analysis.append('Top-2 components (sklearn):\n' + np.array2string(res_sk['components'][:n_components], precision=4))

    # Simple clustering/separation comparison using permutation-aware accuracy on projected space kmeans labels
    from sklearn.cluster import KMeans
    km_np = KMeans(n_clusters=3, random_state=42).fit(res_np['X_projected'])
    km_sk = KMeans(n_clusters=3, random_state=42).fit(res_sk['X_projected'])

    acc_np = permutation_accuracy(y, km_np.labels_)
    acc_sk = permutation_accuracy(y, km_sk.labels_)

    analysis.append(f'Permutation-aware cluster agreement (NumPy PCA projected space vs true labels): {acc_np:.4f}')
    analysis.append(f'Permutation-aware cluster agreement (sklearn PCA projected space vs true labels): {acc_sk:.4f}')

    # Save analysis file
    with open('analysis_report.txt', 'w') as f:
        f.write('PCA Analysis Report\n\n')
        for line in analysis:
            f.write(line + '\n\n')

    print('Analysis written to analysis_report.txt')
    print('\n'.join(analysis))

if __name__ == '__main__':
    main()
