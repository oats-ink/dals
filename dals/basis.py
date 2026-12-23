"""Deterministic linear-algebra helpers for LoRA basis initialization."""

from __future__ import annotations

import math

import torch


def canonical_rows(rows: torch.Tensor) -> torch.Tensor:
    """Flip each row so its largest-magnitude entry (lowest index on ties) is positive."""
    rows = rows.clone()
    pivots = rows.abs().argmax(dim=1)
    signs = torch.sign(rows[torch.arange(rows.shape[0]), pivots])
    signs[signs == 0] = 1.0
    return rows * signs[:, None]


def top_eigen_rows(matrix: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-`rank` eigenvectors of a symmetric matrix as rows (descending), and all eigenvalues."""
    sym = 0.5 * (matrix.double() + matrix.double().T)
    values, vectors = torch.linalg.eigh(sym.cpu())
    order = torch.argsort(values, descending=True, stable=True)
    values = values[order]
    rows = vectors[:, order[:rank]].T.contiguous()
    return canonical_rows(rows), values


def orthonormalize_rows(rows: torch.Tensor) -> torch.Tensor:
    """Deterministic row orthonormalization in CPU float64 (QR with positive R diagonal)."""
    q, r = torch.linalg.qr(rows.double().cpu().T, mode="reduced")
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1.0
    return (q * signs[None, :]).T.contiguous()


def _regularised(metric: torch.Tensor, ridge: float) -> torch.Tensor:
    sym = 0.5 * (metric.double().cpu() + metric.double().cpu().T)
    d = sym.shape[0]
    scale = float(torch.trace(sym).item()) / d
    if not scale > 0:
        raise ValueError("activation second moment must have a positive trace")
    return sym + float(ridge) * scale * torch.eye(d, dtype=torch.float64)


def _inverse_sqrt(matrix: torch.Tensor) -> torch.Tensor:
    values, vectors = torch.linalg.eigh(matrix)
    return (vectors * values.clamp_min(1e-300).rsqrt()[None, :]) @ vectors.T


def generalized_top_rows(
    matrix: torch.Tensor, metric: torch.Tensor, rank: int, ridge: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-`rank` generalized eigenvectors of (matrix, metric + ridge) as rows."""
    inv_sqrt = _inverse_sqrt(_regularised(metric, ridge))
    whitened = inv_sqrt @ (0.5 * (matrix.double().cpu() + matrix.double().cpu().T)) @ inv_sqrt
    rows, values = top_eigen_rows(whitened, rank)
    return canonical_rows(rows @ inv_sqrt), values


def scale_to_reference(rows: torch.Tensor, metric: torch.Tensor) -> torch.Tensor:
    """Scale rows so E||A x||^2 = r * tr(metric) / d, matching a row-orthonormal random A."""
    d = metric.shape[0]
    return rows.double().cpu() * math.sqrt(float(torch.trace(metric.double().cpu()).item()) / d)
