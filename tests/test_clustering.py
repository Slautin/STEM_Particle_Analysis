"""k-means on EDS spectra (analysis.clustering): channel spectra (real) and element shares (twin)."""
import numpy as np
import pytest

from stem_agent.analysis.clustering import cluster_spectra, kmeans, shares, silhouette

ENERGY = -250 + 5 * np.arange(4096)                      # eV, as the real SuperX spectra


def spectrum(peak_kev: float, zero_peak: float = 1000, counts: int = 2000, seed: int = 0) -> np.ndarray:
    """Poisson counts: one X-ray peak + the zero peak at 0 keV."""
    shape = np.exp(-0.5 * ((ENERGY - peak_kev * 1e3) / 60) ** 2) + zero_peak / 1000 * np.exp(-0.5 * (ENERGY / 40) ** 2)
    return np.random.default_rng(seed).poisson(shape / shape.sum() * counts).astype(float)


def test_two_peaks_two_clusters():
    spectra = [spectrum(1.38, seed=i) if i in (0, 3) else spectrum(2.31, seed=i) for i in range(6)]
    clusters, score, share, x = cluster_spectra(np.array(spectra), ENERGY)
    assert clusters.tolist() == [2, 1, 1, 2, 1, 1]       # 1 = the larger group
    assert score > 0.8 and x[0] == pytest.approx(0.4475)              # first bin: 400..495 eV
    assert share.sum(axis=1) == pytest.approx(1.0)


def test_zero_peak_is_left_out():
    spectra = [spectrum(1.38, zero_peak=z, seed=i) for i, z in enumerate((100, 5000, 100, 5000))]
    spectra += [spectrum(2.31, zero_peak=z, seed=9 + i) for i, z in enumerate((5000, 100))]
    clusters, _, _, _ = cluster_spectra(np.array(spectra), ENERGY)
    assert clusters.tolist() == [1, 1, 1, 1, 2, 2]       # by the X-ray peak, not the zero peak


def test_tie_goes_to_the_first_spectrum():
    spectra = [spectrum(2.31 if i % 2 else 1.38, seed=i) for i in range(4)]
    assert cluster_spectra(np.array(spectra), ENERGY)[0].tolist() == [1, 2, 1, 2]


def test_element_shares_twin():
    spectra = np.array([[0.9, 0.1], [0.2, 0.8], [0.85, 0.15], [0.1, 0.9]])
    clusters, score, share, x = cluster_spectra(spectra, None)
    assert clusters.tolist() == [1, 2, 1, 2] and x is None and score > 0.8


def test_identical_spectra_are_one_group():
    clusters, score, _, _ = cluster_spectra(np.tile([0.5, 0.5], (4, 1)), None)
    assert clusters.tolist() == [1, 1, 1, 1] and score == 0.0


def test_empty_window_fails_clearly():
    with pytest.raises(ValueError, match="no 100 eV bin"):
        shares(np.ones((3, 4096)), ENERGY, min_kev=19.99, max_kev=20.0)


def test_kmeans_and_silhouette():
    points = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
    labels = kmeans(points, 2)
    assert labels[0] == labels[1] != labels[2] == labels[3]
    assert silhouette(points, labels) > 0.95
    assert silhouette(points, np.array([0, 1, 0, 1])) < 0
