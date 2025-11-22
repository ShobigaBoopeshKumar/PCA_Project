import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

def scatter_2d(X, labels=None, title='2D Projection', save_path=None):
    plt.figure(figsize=(7,5))
    if labels is None:
        plt.scatter(X[:,0], X[:,1], s=40)
    else:
        plt.scatter(X[:,0], X[:,1], c=labels, s=40)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title(title)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def scatter_3d(X, labels=None, title='3D Projection', save_path=None):
    fig = plt.figure(figsize=(7,6))
    ax = fig.add_subplot(111, projection='3d')
    if labels is None:
        ax.scatter(X[:,0], X[:,1], X[:,2], s=30)
    else:
        ax.scatter(X[:,0], X[:,1], X[:,2], c=labels, s=30)
    ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.set_zlabel('PC3')
    plt.title(title)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
