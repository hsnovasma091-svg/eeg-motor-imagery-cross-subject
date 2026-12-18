import numpy as np

from src.alignment_experiment import align


def test_align_gives_identity_mean_covariance():
    rng = np.random.default_rng(0)
    mixing = rng.normal(size=(17, 17))
    X = np.einsum("cd,ndt->nct", mixing, rng.normal(size=(40, 17, 480)))
    Xa = align(X)
    R = np.einsum("nct,ndt->ncd", Xa, Xa).mean(axis=0) / X.shape[2]
    assert np.allclose(R, np.eye(17), atol=1e-8)


def test_align_keeps_shape():
    X = np.random.default_rng(1).normal(size=(10, 17, 100))
    assert align(X).shape == X.shape
