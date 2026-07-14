"""Metrics for evaluating the Learning by Confusion (LbC) method.

This module provides specialized metrics to automatically evaluate
the quality of the W-shape (or peak) in the accuracy curves generated
by the Learning by Confusion scheme. 

It includes:
- Metrics for coarse scans: Peak isolation score and count penalties
  to evaluate how distinct and singular the accuracy peak is.
- Metrics for fine scans: Fisher-based local parabolic fit to estimate
  the critical temperature precisely and assess the curve's sharpness.
"""

from __future__ import annotations

from typing import Any
import numpy as np

from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

__all__ = [
    "peak_isolation_score",
    "peak_count_penalty",
    "coarse_scan_quality",
    "fisher_fine_scan_v2",
]


def peak_isolation_score(
    confusion_temps: list[float] | np.ndarray, 
    accuracies: list[float] | np.ndarray, 
    edge_frac: float = 0.1
) -> dict[str, Any]:
    """Calculate how well the central maximum is isolated from background noise.

    This is a general metric for the coarse scan that does not assume
    symmetry. It evaluates the prominence of the peak regardless of the 
    shape on its two sides.

    Args:
        confusion_temps: Array of assumed critical temperatures.
        accuracies: Array of test accuracies corresponding to each temperature.
        edge_frac: Fraction of the array to exclude at the edges to avoid
            trivial boundary peaks.

    Returns:
        A dictionary containing the calculated score, the estimated Tc, 
        and other intermediate values (prominence, noise scale, valleys).
    """
    x = np.array(confusion_temps)
    y = np.array(accuracies)
    n = len(y)
    edge = max(1, int(edge_frac * n))

    dynamic_range = float(y.max() - y.min())
    if dynamic_range < 1e-6:
        return {
            'score': 0.0, 
            'Tc_estimate': None,
            'prominence': 0.0,
            'noise_scale': 0.0,
            'left_valley': float(y.min()) if n > 0 else 0.0,
            'right_valley': float(y.min()) if n > 0 else 0.0,
            'dynamic_range': dynamic_range
        }

    # Find the maximum in the interior (excluding trivial boundaries)
    interior = slice(edge, n - edge)
    peak_idx = edge + int(np.argmax(y[interior]))
    peak_val = y[peak_idx]

    # Background noise estimate: use the median of point-to-point differences
    # as a robust estimate of the fluctuation scale, independent of valley depth.
    diffs = np.abs(np.diff(y))
    noise_scale = np.median(diffs) + 1e-9

    # Local prominence: how much the peak exceeds the highest level
    # reachable without dropping below it while moving towards each edge.
    left_min = y[:peak_idx+1].min() if peak_idx > 0 else peak_val
    right_min = y[peak_idx:].min() if peak_idx < n - 1 else peak_val

    # True prominence only requires the peak to clearly exceed 
    # AT LEAST ONE of the two valleys, not necessarily both.
    prominence = peak_val - max(left_min, right_min)

    # Normalize by the noise scale
    score = float(prominence / noise_scale)

    return {
        'score': score,
        'Tc_estimate': float(x[peak_idx]),
        'prominence': float(prominence),
        'noise_scale': float(noise_scale),
        'left_valley': float(left_min),
        'right_valley': float(right_min),
        'dynamic_range': dynamic_range,
    }


def peak_count_penalty(
    accuracies: list[float] | np.ndarray, 
    edge_frac: float = 0.1
) -> dict[str, Any]:
    """Calculate a penalty based on the number of significant peaks.

    Ideally, the W-shape curve should have exactly one prominent peak.
    Multiple peaks suggest an ambiguous or noisy structure.

    Args:
        accuracies: Array of test accuracies corresponding to each temperature.
        edge_frac: Fraction of the array to exclude at the edges.

    Returns:
        A dictionary with the penalty multiplier (1.0 for a single peak, 
        lower for multiple peaks) and the count of significant peaks.
    """
    y = np.array(accuracies)
    n = len(y)
    edge = max(1, int(edge_frac * n))

    diffs = np.abs(np.diff(y))
    noise_scale = np.median(diffs) + 1e-9

    # Find all local maxima in the interior with prominence above 
    # the noise level: these are "real peaks", not mere fluctuations.
    peaks, _ = find_peaks(y[edge:n-edge], prominence=noise_scale)

    n_significant_peaks = len(peaks)

    # Penalty: 1.0 if there is exactly one significant peak,
    # decreases if there are more (ambiguous/noisy structure),
    # 0.0 if no significant peaks are found.
    if n_significant_peaks > 0:
        penalty = 1.0 / n_significant_peaks
    else:
        penalty = 0.0

    return {
        'n_significant_peaks': n_significant_peaks,
        'penalty': penalty,
    }


def coarse_scan_quality(
    confusion_temps: list[float] | np.ndarray, 
    accuracies: list[float] | np.ndarray, 
    edge_frac: float = 0.1
) -> dict[str, Any]:
    """Evaluate the overall quality of the Learning by Confusion coarse scan.

    Combines the isolation score with the peak count penalty to provide
    a single robust evaluation metric.

    Args:
        confusion_temps: Array of assumed critical temperatures.
        accuracies: Array of test accuracies corresponding to each temperature.
        edge_frac: Fraction of the array to exclude at the edges.

    Returns:
        A dictionary merging all isolation metrics, penalties, and the final score.
    """
    iso = peak_isolation_score(confusion_temps, accuracies, edge_frac)
    cnt = peak_count_penalty(accuracies, edge_frac)

    return {
        'score': iso.get('score', 0.0) * cnt.get('penalty', 0.0),
        'Tc_estimate': iso.get('Tc_estimate'),
        'isolation': iso.get('score', 0.0),
        'n_peaks': cnt.get('n_significant_peaks', 0),
        'left_valley': iso.get('left_valley', 0.0),
        'right_valley': iso.get('right_valley', 0.0),
        'dynamic_range': iso.get('dynamic_range', 0.0),
    }


def fisher_fine_scan_v2(
    confusion_temps: list[float] | np.ndarray, 
    accuracies: list[float] | np.ndarray, 
    smooth_sigma: float = 1.0,
    fit_window: int = 5
) -> dict[str, Any]:
    """Estimate Tc and curve sharpness using a local parabolic fit.

    Args:
        confusion_temps: Array of assumed critical temperatures.
        accuracies: Array of test accuracies.
        smooth_sigma: Sigma for the 1D Gaussian filter applied to the 
            accuracies before fitting. If <= 0, no smoothing is applied.
        fit_window: Number of points to include in the local parabolic fit.

    Returns:
        A dictionary containing the normalized Fisher score (kappa_norm), 
        the precise parabolic Tc estimate, and curve dynamics.
    """
    x = np.array(confusion_temps, dtype=float)
    y = np.array(accuracies, dtype=float)
    n = len(y)

    if smooth_sigma > 0:
        y_s = gaussian_filter1d(y, sigma=smooth_sigma)
    else:
        y_s = y.copy()

    dynamic_range = float(y_s.max() - y_s.min())
    T_range = float(x[-1] - x[0])
    
    if dynamic_range < 1e-6:
        return {
            'score': 0.0, 'Tc_estimate': None, 'kappa': 0.0,
            'kappa_norm': 0.0, 'sigma_Tc': 0.0, 'dynamic_range': dynamic_range
        }

    peak_idx = int(np.argmax(y_s))
    if peak_idx == 0 or peak_idx == n - 1:
        return {
            'score': 0.0, 'Tc_estimate': None, 'kappa': 0.0,
            'kappa_norm': 0.0, 'sigma_Tc': 0.0, 'dynamic_range': dynamic_range,
            'warning': 'Peak at the boundary'
        }

    # Window centered on the peak
    half = fit_window // 2
    lo = max(0, peak_idx - half)
    hi = min(n, peak_idx + half + 1)

    x_w = x[lo:hi]
    y_w = y_s[lo:hi]

    # Parabolic fit: y = a(T - Tc)^2 + b(T - Tc) + c
    # kappa = -2a
    coeffs = np.polyfit(x_w - x[peak_idx], y_w, 2)
    kappa = -2.0 * coeffs[0]  # Positive for a peak

    kappa_norm = float(kappa * (T_range**2) / dynamic_range)
    sigma_Tc = float(1.0 / np.sqrt(max(kappa, 1e-9)))

    # Tc estimated from the parabola's vertex, more precise than the discrete max
    Tc_parabola = float(x[peak_idx] - coeffs[1] / (2.0 * coeffs[0]))

    return {
        'score': kappa_norm,
        'Tc_estimate': Tc_parabola, 
        'kappa': float(kappa),
        'kappa_norm': kappa_norm,
        'sigma_Tc': sigma_Tc,
        'dynamic_range': dynamic_range,
    }