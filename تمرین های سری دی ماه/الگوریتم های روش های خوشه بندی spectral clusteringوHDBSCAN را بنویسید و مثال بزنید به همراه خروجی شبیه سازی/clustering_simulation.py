"""Clustering simulation. Requires scikit-learn >= 1.3."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import SpectralClustering, HDBSCAN
from sklearn.metrics import adjusted_rand_score


def main():
    out = Path(__file__).resolve().parent / 'simulation_output'
    out.mkdir(exist_ok=True)
    X, y = make_moons(n_samples=300, noise=0.055, random_state=42)
    rng = np.random.default_rng(42)
    Z = np.vstack([rng.normal([-2, 0], 0.12, (120, 2)),
                   rng.normal([2, 0], 0.40, (180, 2)),
                   rng.uniform([-4, -3], [4, 3], (35, 2))])
    truth = np.repeat([0, 1, -1], [120, 180, 35])
    experiments = [
        ('Spectral', X, y, SpectralClustering(n_clusters=2, affinity='nearest_neighbors', n_neighbors=12, random_state=42)),
        ('HDBSCAN', Z, truth, HDBSCAN(min_cluster_size=25, min_samples=10))]
    for name, data, target, model in experiments:
        labels = model.fit_predict(data)
        counts = dict(zip(*np.unique(labels, return_counts=True)))
        ari = adjusted_rand_score(target, labels)
        print(name, 'counts:', counts, 'ARI:', round(ari, 4))
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
        ax[0].scatter(*data.T, s=13, c='slategray'); ax[0].set_title('Input data')
        for label in sorted(set(labels)):
            mask = labels == label
            ax[1].scatter(*data[mask].T, s=15, label='Noise' if label == -1 else f'Cluster {label}', c='gray' if label == -1 else None)
        ax[1].set_title(f'{name} | ARI = {ari:.3f}'); ax[1].legend(loc='best', fontsize=8)
        for a in ax:
            a.set_xlabel('x1'); a.set_ylabel('x2'); a.grid(alpha=.15); a.set_aspect('equal', adjustable='box')
        fig.savefig(out / f'{name}.png', dpi=180)
        np.savetxt(out / f'{name}.csv', np.column_stack([data, target, labels]), delimiter=',', header='x1,x2,true_label,predicted_label', comments='')
    plt.show()

if __name__ == '__main__':
    main()
