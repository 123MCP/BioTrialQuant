"""Correlated Gaussian, Student-t, and independent copula samplers for portfolio simulation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, stdtr

from biotrialquant.schemas import CopulaType


def build_block_correlation_matrix(
    n_assets: int,
    n_clusters: int = 10,
    rho_intra: float = 0.25,
    inter_cluster_ratio: float = 0.25,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build a block-correlated asset correlation matrix and its lower Cholesky factor.

    Assets are assigned deterministically across ``eff_clusters = min(n_clusters, n_assets)``
    biological/indication clusters via ``asset_idx % eff_clusters``. Pairs within the same
    cluster receive correlation ``rho_intra``; cross-cluster pairs receive
    ``inter_cluster_ratio * rho_intra``; diagonal entries are ``1.0``. If the constructed
    matrix is not strictly positive definite, eigenvalues are projected onto ``[1e-8, inf)``
    and the matrix is rescaled back to a unit-diagonal correlation matrix before factorization.
    """
    if n_assets < 1:
        raise ValueError(f"n_assets must be >= 1, got {n_assets}.")
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters}.")

    eff_clusters = min(n_clusters, n_assets)
    cluster_ids = np.arange(n_assets, dtype=np.int64) % eff_clusters
    same_cluster = cluster_ids[:, None] == cluster_ids[None, :]

    rho_intra_f = float(rho_intra)
    rho_inter_f = float(inter_cluster_ratio) * rho_intra_f

    corr = np.where(same_cluster, rho_intra_f, rho_inter_f).astype(np.float64)
    np.fill_diagonal(corr, 1.0)
    corr = 0.5 * (corr + corr.T)

    eigvals, eigvecs = np.linalg.eigh(corr)
    if float(eigvals[0]) >= 1e-8:
        cholesky_l = np.asarray(np.linalg.cholesky(corr), dtype=np.float64)
        return corr, cholesky_l

    floor = 1e-8
    corr_psd = corr
    for _ in range(8):
        clipped = np.maximum(eigvals, floor)
        projected = (eigvecs * clipped) @ eigvecs.T
        projected = 0.5 * (projected + projected.T)
        diag_sqrt = np.sqrt(np.maximum(np.diag(projected), 1e-12))
        corr_psd = projected / np.outer(diag_sqrt, diag_sqrt)
        corr_psd = 0.5 * (corr_psd + corr_psd.T)
        np.fill_diagonal(corr_psd, 1.0)
        try:
            cholesky_l = np.asarray(np.linalg.cholesky(corr_psd), dtype=np.float64)
            return corr_psd, cholesky_l
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(corr_psd)
            floor *= 10.0

    raise np.linalg.LinAlgError("Failed to project correlation matrix to positive definite form.")


def sample_copula_uniforms(
    cholesky_factor: NDArray[np.float64],
    n_sims: int,
    copula: CopulaType,
    rng: np.random.Generator,
    df: float = 4.0,
    shared_radial_shock: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Draw ``(n_sims, n_assets)`` correlated Uniform(0, 1) variates from a copula.

    All draws are strictly vectorized using NumPy and ``scipy.special`` CDFs (``ndtr`` and
    ``stdtr``), and clipped to ``[1e-12, 1.0 - 1e-12]`` for numerical safety.
    """
    if cholesky_factor.ndim != 2 or cholesky_factor.shape[0] != cholesky_factor.shape[1]:
        raise ValueError(
            f"cholesky_factor must be a square 2D matrix, got shape {cholesky_factor.shape}."
        )
    if n_sims < 1:
        raise ValueError(f"n_sims must be >= 1, got {n_sims}.")

    n_assets = cholesky_factor.shape[0]
    eps = 1e-12

    if copula == "independent":
        uniforms = rng.uniform(eps, 1.0 - eps, size=(n_sims, n_assets))
        return np.asarray(uniforms, dtype=np.float64)

    z = rng.standard_normal((n_sims, n_assets)) @ cholesky_factor.T

    if copula == "gaussian":
        ndtr(z, out=z)
        np.clip(z, eps, 1.0 - eps, out=z)
        return np.asarray(z, dtype=np.float64)

    if copula == "student_t":
        if df <= 0.0:
            raise ValueError(f"df must be > 0 for student_t copula, got {df}.")
        if shared_radial_shock is not None:
            w = np.asarray(shared_radial_shock, dtype=np.float64)
            if w.ndim == 1 and w.shape[0] == n_sims:
                w = w[:, None]
            if w.shape != (n_sims, 1):
                raise ValueError(
                    f"shared_radial_shock must have shape ({n_sims}, 1) or ({n_sims},), "
                    f"got {shared_radial_shock.shape}."
                )
            if not np.all(w > 0.0):
                raise ValueError("shared_radial_shock entries must be strictly positive.")
        else:
            w = rng.chisquare(df=df, size=(n_sims, 1))

        z /= np.sqrt(w / df)
        stdtr(df, z, out=z)
        np.clip(z, eps, 1.0 - eps, out=z)
        return np.asarray(z, dtype=np.float64)

    raise ValueError(f"Unsupported copula type: {copula!r}.")


__all__ = [
    "build_block_correlation_matrix",
    "sample_copula_uniforms",
]
