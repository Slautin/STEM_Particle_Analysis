"""Group EDS spectra by shape: basic k-means, no element list needed.

    shares(spectra, energy_ev, min_kev, max_kev, bin_ev) -> (shares, x)
        real: energy window (min_kev drops the zero peak and C K) -> bins of bin_ev -> share of
        the counts per bin (shape, not intensity); x = bin centres, keV
        twin (energy_ev None, one value per element): share per element; x = None
    features(shares, n_pc) -> sqrt (counting noise about equal everywhere) -> PCA, n_pc components
        (the main differences between spectra; the rest is mostly counting noise)
    kmeans(features, k) -> labels 0..k-1: the best of 20 starts (smallest spread)
    silhouette(features, labels) -> -1..1: how well the clusters separate (> 0.5 clear, < 0.25 weak)
    cluster_spectra(spectra, energy_ev, k, min_kev, max_kev, bin_ev, n_pc)
        -> (cluster per spectrum 1..k: 1 = the largest group, on a tie the first spectrum's;
            silhouette; shares; x)
"""
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist


def shares(spectra: np.ndarray, energy_ev: np.ndarray | None, min_kev: float = 0.4,
           max_kev: float = 20.0, bin_ev: float = 100.0) -> tuple[np.ndarray, np.ndarray | None]:
    x = np.asarray(spectra, dtype=np.float64)
    centres = None
    if energy_ev is not None:
        keep = (energy_ev >= min_kev * 1e3) & (energy_ev < max_kev * 1e3)
        n = max(1, round(bin_ev / (energy_ev[1] - energy_ev[0])))         # channels per bin
        x, energy = x[:, keep], energy_ev[keep]
        cut = x.shape[1] // n * n
        if cut == 0:
            raise ValueError(f"no {bin_ev:g} eV bin between {min_kev} and {max_kev} keV")
        x = x[:, :cut].reshape(len(x), -1, n).sum(axis=2)
        centres = energy[:cut].reshape(-1, n).mean(axis=1) / 1e3
    return x / np.maximum(x.sum(axis=1, keepdims=True), 1e-12), centres


def features(shares: np.ndarray, n_pc: int = 3) -> np.ndarray:
    x = np.sqrt(shares)
    x = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:n_pc].T


def kmeans(features: np.ndarray, k: int, n_init: int = 20, seed: int = 0) -> np.ndarray:
    best, best_spread = None, np.inf
    for i in range(n_init):
        centres, labels = kmeans2(features, k, minit="++", missing="raise", rng=np.random.default_rng(seed + i))
        spread = float(((features - centres[labels]) ** 2).sum())
        if len(np.unique(labels)) == k and spread < best_spread:
            best, best_spread = labels, spread
    if best is None:
        raise ValueError(f"k-means found no {k} separate clusters")
    return best


def silhouette(features: np.ndarray, labels: np.ndarray) -> float:
    distance = cdist(features, features)
    scores = []
    for i, label in enumerate(labels):
        same = labels == label
        if same.sum() == 1:
            scores.append(0.0)                                # a cluster of one: no score
            continue
        inside = distance[i, same].sum() / (same.sum() - 1)
        nearest = min(distance[i, labels == other].mean() for other in np.unique(labels) if other != label)
        scores.append((nearest - inside) / max(nearest, inside))
    return float(np.mean(scores))


def cluster_spectra(spectra: np.ndarray, energy_ev: np.ndarray | None, k: int = 2,
                    min_kev: float = 0.4, max_kev: float = 20.0, bin_ev: float = 100.0,
                    n_pc: int = 3) -> tuple[np.ndarray, float, np.ndarray, np.ndarray | None]:
    share, x = shares(spectra, energy_ev, min_kev, max_kev, bin_ev)
    f = features(share, n_pc)
    if len(np.unique(f.round(12), axis=0)) < k:               # fewer different spectra than k
        return np.ones(len(f), dtype=int), 0.0, share, x
    labels = kmeans(f, k)
    sizes = np.bincount(labels, minlength=k)
    order = sorted(range(k), key=lambda c: (-sizes[c], np.flatnonzero(labels == c)[0]))
    rank = np.empty(k, dtype=int)
    rank[order] = np.arange(1, k + 1)                         # 1 = the largest; tie: the first spectrum's
    return rank[labels], silhouette(f, labels), share, x
