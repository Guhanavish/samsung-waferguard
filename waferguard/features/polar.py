"""Polar wafer geometry and FeatureExtractor strategy classes (PRD Sections 5.1 & 6.2)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

from waferguard.core.protocols import FeatureExtractor

N_RADIAL_BINS = 10
N_ANGULAR_SECTORS = 16


def polar_coordinates(
    h: int, w: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute polar grids ``(r, theta, r_hat)`` for a ``(h, w)`` wafer grid (Section 5.1).

    Formulas:
        - ``c_x = (w - 1) / 2``, ``c_y = (h - 1) / 2``
        - ``x = j - c_x``, ``y = c_y - i``
        - ``r = sqrt(x^2 + y^2)``, ``theta = atan2(y, x)`` in ``(-pi, pi]`` (``r=0 -> theta=0``)
        - ``r_hat = r / r_max``

    Args:
        h: Grid height (rows).
        w: Grid width (cols).

    Returns:
        Tuple of float64 arrays ``(r, theta, r_hat)`` each of shape ``(h, w)``.
    """
    yy, xx = np.mgrid[0:h, 0:w]
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    x = xx.astype(np.float64) - cx
    y = cy - yy.astype(np.float64)

    r = np.sqrt(x * x + y * y)
    theta = np.arctan2(y, x)
    # Edge case: die exactly at centre (r == 0) has theta = 0.0
    theta = np.where(r == 0.0, 0.0, theta)
    r_max = float(np.max(r)) if r.size > 0 else 1.0
    r_hat = r / max(r_max, 1e-12)
    return r, theta, r_hat


def radial_density_histogram(
    pass_mask: npt.NDArray[np.bool_],
    fail_mask: npt.NDArray[np.bool_],
    n_bins: int = N_RADIAL_BINS,
) -> npt.NDArray[np.float32]:
    """Compute 10-bin radial failure density ``D(k) = fail(k) / all_dies(k)`` (Section 5.1).

    Empty wafers (no failing dies or no valid dies in a ring) return 0.0 with no
    division-by-zero warnings.

    Args:
        pass_mask: Boolean ``(h, w)`` mask of passing dies.
        fail_mask: Boolean ``(h, w)`` mask of failing dies.
        n_bins: Number of radial rings (default 10).

    Returns:
        Float32 array of shape ``(n_bins,)`` with values in ``[0, 1]``.
    """
    h, w = fail_mask.shape
    die_mask = pass_mask | fail_mask
    if not np.any(fail_mask) or not np.any(die_mask):
        return np.zeros(n_bins, dtype=np.float32)

    r, _theta, _r_hat = polar_coordinates(h, w)
    r_max = float(np.max(r[die_mask]))
    r_hat = r / max(r_max, 1e-12)

    bin_idx = np.clip(np.floor(r_hat * n_bins).astype(np.int64), 0, n_bins - 1)
    die_counts = np.bincount(bin_idx[die_mask], minlength=n_bins).astype(np.float64)
    fail_counts = np.bincount(bin_idx[fail_mask], minlength=n_bins).astype(np.float64)
    density = np.divide(
        fail_counts, die_counts, out=np.zeros(n_bins, dtype=np.float64), where=die_counts > 0
    )
    return density.astype(np.float32)


def angular_histogram(
    pass_mask: npt.NDArray[np.bool_],
    fail_mask: npt.NDArray[np.bool_],
    n_sectors: int = N_ANGULAR_SECTORS,
) -> npt.NDArray[np.float32]:
    """Compute 16-sector angular failure profile ``A(m)`` over ``(-pi, pi]`` (Section 5.1).

    ``atan2(0, -1) = pi`` maps deterministically into the last sector (``n_sectors - 1``).

    Args:
        pass_mask: Boolean ``(h, w)`` mask of passing dies.
        fail_mask: Boolean ``(h, w)`` mask of failing dies.
        n_sectors: Number of angular sectors (default 16).

    Returns:
        Float32 array of shape ``(n_sectors,)`` with values in ``[0, 1]``.
    """
    h, w = fail_mask.shape
    die_mask = pass_mask | fail_mask
    if not np.any(fail_mask) or not np.any(die_mask):
        return np.zeros(n_sectors, dtype=np.float32)

    _r, theta, _r_hat = polar_coordinates(h, w)
    # Map (-pi, pi] -> [0, n_sectors - 1]; theta == pi lands in n_sectors - 1
    frac = (theta + np.pi) / (2.0 * np.pi)
    sec_idx = np.clip(np.floor(frac * n_sectors).astype(np.int64), 0, n_sectors - 1)
    sec_idx = np.where(np.isclose(theta, np.pi), n_sectors - 1, sec_idx)

    die_counts = np.bincount(sec_idx[die_mask], minlength=n_sectors).astype(np.float64)
    fail_counts = np.bincount(sec_idx[fail_mask], minlength=n_sectors).astype(np.float64)
    prof = np.divide(
        fail_counts, die_counts, out=np.zeros(n_sectors, dtype=np.float64), where=die_counts > 0
    )
    return prof.astype(np.float32)


def lineness_score(fail_mask: npt.NDArray[np.bool_]) -> float:
    """Compute line-ness = largest eigenvalue ratio of failing-die ``(x, y)`` covariance.

    Returns ~1.0 for thin linear scratches, ~0.5 for symmetric blobs/rings, and 0.0 when
    fewer than 3 failing dies exist.
    """
    ys, xs = np.nonzero(fail_mask)
    if len(xs) < 3:
        return 0.0
    h, w = fail_mask.shape
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    pts = np.column_stack([xs.astype(np.float64) - cx, cy - ys.astype(np.float64)])
    cov = np.cov(pts, rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)
    total = float(np.sum(np.maximum(eigvals, 0.0)))
    if total <= 1e-12:
        return 0.0
    return float(np.clip(np.max(eigvals) / total, 0.0, 1.0))


class RadialDensityExtractor:
    """Strategy extractor producing 10-bin radial density ``rad_d0..rad_d9`` + edge ratio."""

    name: str = "radial_density"

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
        """Extract radial density histogram and edge/center ratios for ``[N,3,64,64]`` maps."""
        n = int(maps.shape[0])
        h, w = int(maps.shape[2]), int(maps.shape[3])
        r, _theta, _r_hat = polar_coordinates(h, w)
        r32 = np.asarray(r, dtype=np.float32)[None, :, :]

        pass_m = maps[:, 0] > 0
        fail_m = maps[:, 1] > 0
        die_m = pass_m | fail_m

        # Per-wafer r_max across valid dies (vectorised across entire batch,
        # float32/int16 to keep peak memory bounded across 16 ProcessPool workers)
        r_masked = np.where(die_m, r32, np.float32(0.0))
        r_max = np.maximum(r_masked.max(axis=(1, 2)), np.float32(1e-12))
        r_hat = r32 / r_max[:, None, None]
        bin_idx = np.clip(
            np.floor(r_hat * N_RADIAL_BINS).astype(np.int16), 0, N_RADIAL_BINS - 1
        )

        out = np.zeros((n, N_RADIAL_BINS), dtype=np.float32)
        for k in range(N_RADIAL_BINS):
            in_bin = bin_idx == k
            d_cnt = np.count_nonzero(die_m & in_bin, axis=(1, 2)).astype(np.float64)
            f_cnt = np.count_nonzero(fail_m & in_bin, axis=(1, 2)).astype(np.float64)
            out[:, k] = np.divide(
                f_cnt, d_cnt, out=np.zeros(n, dtype=np.float64), where=d_cnt > 0
            ).astype(np.float32)

        total_fail = np.count_nonzero(fail_m, axis=(1, 2)).astype(np.float64)
        edge_fail = np.count_nonzero(fail_m & (r_hat >= 0.80), axis=(1, 2)).astype(np.float64)
        center_fail = np.count_nonzero(fail_m & (r_hat <= 0.35), axis=(1, 2)).astype(np.float64)
        donut_fail = np.count_nonzero(
            fail_m & (r_hat >= 0.40) & (r_hat <= 0.70), axis=(1, 2)
        ).astype(np.float64)

        cols: dict[str, npt.NDArray[np.float32]] = {
            f"rad_d{k}": out[:, k] for k in range(N_RADIAL_BINS)
        }
        cols["edge_ratio"] = np.divide(
            edge_fail, total_fail, out=np.zeros(n, dtype=np.float64), where=total_fail > 0
        ).astype(np.float32)
        cols["center_ratio"] = np.divide(
            center_fail, total_fail, out=np.zeros(n, dtype=np.float64), where=total_fail > 0
        ).astype(np.float32)
        cols["donut_ratio"] = np.divide(
            donut_fail, total_fail, out=np.zeros(n, dtype=np.float64), where=total_fail > 0
        ).astype(np.float32)
        return pd.DataFrame(cols)


class AngularHistogramExtractor:
    """Strategy extractor producing 16-sector angular histogram ``ang_a0..ang_a15`` + peakiness."""

    name: str = "angular_histogram"

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
        """Extract 16-sector angular failure profile and angular max/std summary."""
        n = int(maps.shape[0])
        h, w = int(maps.shape[2]), int(maps.shape[3])
        _r, theta, _r_hat = polar_coordinates(h, w)
        frac = (theta + np.pi) / (2.0 * np.pi)
        sec_idx = np.clip(
            np.floor(frac * N_ANGULAR_SECTORS).astype(np.int64), 0, N_ANGULAR_SECTORS - 1
        )
        sec_idx = np.where(np.isclose(theta, np.pi), N_ANGULAR_SECTORS - 1, sec_idx)

        pass_m = maps[:, 0] > 0
        fail_m = maps[:, 1] > 0
        die_m = pass_m | fail_m

        out = np.zeros((n, N_ANGULAR_SECTORS), dtype=np.float32)
        for m in range(N_ANGULAR_SECTORS):
            in_sec = sec_idx[None, :, :] == m
            d_cnt = np.count_nonzero(die_m & in_sec, axis=(1, 2)).astype(np.float64)
            f_cnt = np.count_nonzero(fail_m & in_sec, axis=(1, 2)).astype(np.float64)
            out[:, m] = np.divide(
                f_cnt, d_cnt, out=np.zeros(n, dtype=np.float64), where=d_cnt > 0
            ).astype(np.float32)

        cols: dict[str, npt.NDArray[np.float32]] = {
            f"ang_a{m}": out[:, m] for m in range(N_ANGULAR_SECTORS)
        }
        cols["ang_max"] = out.max(axis=1).astype(np.float32)
        cols["ang_std"] = out.std(axis=1).astype(np.float32)
        return pd.DataFrame(cols)


class LinenessExtractor:
    """Strategy extractor computing covariance line-ness score and overall fail density."""

    name: str = "lineness"

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
        """Compute line-ness score for each wafer in ``[N,3,64,64]``."""
        n = int(maps.shape[0])
        h, w = int(maps.shape[2]), int(maps.shape[3])
        yy, xx = np.mgrid[0:h, 0:w]
        x_grid = (xx.astype(np.float32) - (w - 1) / 2.0)[None, :, :]
        y_grid = ((h - 1) / 2.0 - yy.astype(np.float32))[None, :, :]

        fail_m = maps[:, 1] > 0
        die_m = (maps[:, 0] > 0) | fail_m
        cnt = np.count_nonzero(fail_m, axis=(1, 2)).astype(np.float64)
        valid = cnt >= 3.0

        # Vectorised 2x2 covariance eigenvalues across all N wafers (no Python loop!)
        # float32 grids + einsum keep per-worker peak memory low on 16-worker
        # ProcessPoolExecutor runs against the full 2.1 GB WM-811K memmap.
        f_float = fail_m.astype(np.float32)
        mean_x = np.divide(
            (f_float * x_grid).sum(axis=(1, 2), dtype=np.float64),
            cnt,
            out=np.zeros(n, dtype=np.float64),
            where=valid,
        )
        mean_y = np.divide(
            (f_float * y_grid).sum(axis=(1, 2), dtype=np.float64),
            cnt,
            out=np.zeros(n, dtype=np.float64),
            where=valid,
        )
        dx = (x_grid - mean_x[:, None, None].astype(np.float32)) * f_float
        dy = (y_grid - mean_y[:, None, None].astype(np.float32)) * f_float
        denom = np.maximum(cnt - 1.0, 1.0)
        cxx = np.einsum("ijk,ijk->i", dx, dx, dtype=np.float64) / denom
        cyy = np.einsum("ijk,ijk->i", dy, dy, dtype=np.float64) / denom
        cxy = np.einsum("ijk,ijk->i", dx, dy, dtype=np.float64) / denom

        trace = cxx + cyy
        disc = np.sqrt(np.maximum((cxx - cyy) ** 2 + 4.0 * cxy * cxy, 0.0))
        lam1 = 0.5 * (trace + disc)
        lam2 = np.maximum(0.5 * (trace - disc), 0.0)
        lam_sum = lam1 + lam2
        line = np.divide(
            lam1,
            lam_sum,
            out=np.zeros(n, dtype=np.float64),
            where=valid & (lam_sum > 1e-12),
        )
        die_cnt = np.count_nonzero(die_m, axis=(1, 2)).astype(np.float64)
        fail_dens = np.divide(cnt, die_cnt, out=np.zeros(n, dtype=np.float64), where=die_cnt > 0)
        return pd.DataFrame(
            {
                "lineness": np.clip(line, 0.0, 1.0).astype(np.float32),
                "fail_density": fail_dens.astype(np.float32),
            }
        )


DEFAULT_EXTRACTORS: tuple[FeatureExtractor, ...] = (
    RadialDensityExtractor(),
    AngularHistogramExtractor(),
    LinenessExtractor(),
)


def extract_polar_features(
    maps: npt.NDArray[np.uint8],
    extractors: Sequence[FeatureExtractor] = DEFAULT_EXTRACTORS,
) -> pd.DataFrame:
    """Run all registered ``FeatureExtractor`` strategies over a wafer batch."""
    parts = [ext.extract(maps) for ext in extractors]
    return pd.concat(parts, axis=1)
