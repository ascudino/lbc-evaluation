"""Visualization and results analysis module for Learning by Confusion.

This module provides high-level functions to visualize the accuracy W-curves
and print terminal tables summarizing the metrics of the confusion scheme.
It interfaces automatically with the saved outputs in the `results/` and
`sessions/` directories.

It includes:
- `plot_single_run`, `plot_repeated_runs`: Graphing functions for accuracy
  curves with integrated metric text boxes.
- `print_coarse_single_table`, `print_fine_single_table`: Terminal tables
  for individual run metrics.
- `print_coarse_repeated_table`, `print_fine_repeated_table`: Terminal
  tables for aggregated statistics (mean and standard deviation).
"""

from __future__ import annotations

import os
import glob
from typing import Any

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# Import data loaders and metric functions from sister modules
from .confusion_training import load_confusion_results, load_scan_stats
from .metrics import coarse_scan_quality, fisher_fine_scan_v2

__all__ = [
    "plot_single_run",
    "plot_repeated_runs",
    "print_coarse_single_table",
    "print_fine_single_table",
    "print_coarse_repeated_table",
    "print_fine_repeated_table",
    "plot_Tc_std_vs_neurons",
    "plot_quality_metrics_vs_neurons",

]


# =============================================================================
# Internal Helpers
# =============================================================================

def _get_model_prefix(model_name: str, hidden_dim: int | None) -> str:
    """Format the model prefix expected in filenames for single runs."""
    if hidden_dim is not None:
        return f"{model_name}_{hidden_dim}"
    return model_name


def _get_session_prefix(model_name: str, hidden_dim: int | None) -> str:
    """Format the prefix for session directories (e.g., shallow2)."""
    base = model_name.replace('_model', '')
    if hidden_dim is not None:
        return f"{base}{hidden_dim}"
    return base


def _format_title(model_name: str, hidden_dim: int | None) -> str:
    """Format the title for the plots."""
    name = model_name.capitalize().replace('_', ' ')
    if hidden_dim is not None:
        return f"{name} with {hidden_dim} hidden neurons"
    return name


def _find_latest_single_run(results_dir: str, prefix: str, scan: str) -> str | None:
    """Find the most recently saved .txt file for a given model and scan type."""
    pattern = os.path.join(results_dir, f"{prefix}_{scan}_*.txt")
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def _format_metric_box(metrics: dict[str, Any], scan: str) -> str:
    """Generate the multiline string for the matplotlib text box."""
    if metrics.get('Tc_estimate') is None:
        return "Metrics unavailable\n(Curve too flat)"
        
    lines = []
    
    if scan == 'coarse':
        lines.append(f"Coarse Scan Quality: {metrics.get('score', 0.0):.2f}")
        lines.append(f"Isolation Score: {metrics.get('isolation', 0.0):.2f}")
        lines.append(f"Peaks: {metrics.get('n_peaks', 0)}")
    elif scan == 'fine':
        lines.append(f"Curvature: {metrics.get('kappa', 0.0):.2f}")
        lines.append(f"Norm Score: {metrics.get('kappa_norm', 0.0):.2f}")
        lines.append(f"Sigma Tc: {metrics.get('sigma_Tc', 0.0):.4f}")
        
    return '\n'.join(lines)


# =============================================================================
# Plotting Functions
# =============================================================================

def plot_single_run(
    model_name: str, 
    hidden_dim: int | None = None, 
    true_tc: float | None = None, 
    results_dir: str | os.PathLike = './results'
) -> None:
    """Plot accuracy curves and metrics for a single Learning by Confusion run.

    Automatically looks for both 'coarse' and 'fine' scan results for the
    specified model in the results directory. Plots them side-by-side if
    both are available.

    Args:
        model_name: Base name of the model (e.g., 'shallow_model').
        hidden_dim: Number of hidden neurons, if applicable.
        true_tc: Theoretical critical temperature for reference plotting.
        results_dir: Directory where the single run `.txt` files are saved.
    """
    prefix = _get_model_prefix(model_name, hidden_dim)
    
    file_coarse = _find_latest_single_run(results_dir, prefix, 'coarse')
    file_fine = _find_latest_single_run(results_dir, prefix, 'fine')

    if not file_coarse and not file_fine:
        print(f"No results found for {prefix} in '{results_dir}'.")
        return

    n_panels = sum(x is not None for x in [file_coarse, file_fine])
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]  # Make it iterable
    
    fig.suptitle(_format_title(model_name, hidden_dim), fontsize=14)
    ax_idx = 0

    # Coarse Scan Plot
    if file_coarse:
        data = load_confusion_results(file_coarse)
        x, y = data['temps'], data['accuracies']
        metrics = coarse_scan_quality(x, y)
        
        ax = axes[ax_idx]
        ax.plot(x, y, 'o-', color='steelblue', markersize=4, label='Accuracy')
        
        if metrics['Tc_estimate'] is not None:
            ax.axvline(metrics['Tc_estimate'], color='green', linestyle='-', label=f"Est. Tc: {metrics['Tc_estimate']:.3f}")
        if true_tc is not None:
            ax.axvline(true_tc, color='red', linestyle='--', label=f"True Tc: {true_tc}")
            
        box_text = _format_metric_box(metrics, 'coarse')
        props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
        ax.text(0.05, 0.95, box_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)

        ax.set_title('Coarse Scan')
        ax.set_xlabel("Assumed Critical Temperature ($T'_c$)")
        ax.set_ylabel('Accuracy (%)')
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right')
        ax_idx += 1

    # Fine Scan Plot
    if file_fine:
        data = load_confusion_results(file_fine)
        x, y = data['temps'], data['accuracies']
        metrics = fisher_fine_scan_v2(x, y)
        
        ax = axes[ax_idx]
        ax.plot(x, y, 's-', color='firebrick', markersize=4, label='Accuracy')
        
        if metrics['Tc_estimate'] is not None:
            ax.axvline(metrics['Tc_estimate'], color='green', linestyle='-', label=f"Est. Tc: {metrics['Tc_estimate']:.4f}")
        if true_tc is not None:
            ax.axvline(true_tc, color='red', linestyle='--', label=f"True Tc: {true_tc}")
            
        box_text = _format_metric_box(metrics, 'fine')
        props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
        ax.text(0.05, 0.95, box_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)

        ax.set_title('Fine Scan')
        ax.set_xlabel("Assumed Critical Temperature ($T'_c$)")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right')

    plt.tight_layout()
    plt.show()


def plot_repeated_runs(
    model_name: str, 
    hidden_dim: int | None = None, 
    true_tc: float | None = None, 
    sessions_dir: str | os.PathLike = './sessions'
) -> None:
    """Plot accuracy curves with error bars for repeated LbC runs.

    Looks for structured session folders (e.g., 'shallow8_coarse')
    in the sessions directory, aggregates the results, and plots the mean
    accuracy with standard deviation bounds.

    Args:
        model_name: Base name of the model.
        hidden_dim: Number of hidden neurons, if applicable.
        true_tc: Theoretical critical temperature for reference plotting.
        sessions_dir: Directory where repeated run sessions are stored.
    """
    session_prefix = _get_session_prefix(model_name, hidden_dim)
    dir_coarse = os.path.join(sessions_dir, f"{session_prefix}_coarse")
    dir_fine = os.path.join(sessions_dir, f"{session_prefix}_fine")

    has_coarse = os.path.isdir(dir_coarse)
    has_fine = os.path.isdir(dir_fine)

    if not has_coarse and not has_fine:
        print(f"No session folders found for {session_prefix} in '{sessions_dir}'.")
        return

    n_panels = sum([has_coarse, has_fine])
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]
    
    fig.suptitle(_format_title(model_name, hidden_dim), fontsize=14)
    ax_idx = 0

    if has_coarse:
        res = load_scan_stats(dir_coarse)
        x = np.array(res['confusion_temps'])
        y_mean = res['accs_mean']
        y_err = res['accs_std']
        
        ax = axes[ax_idx]
        ax.errorbar(x, y_mean, yerr=y_err, fmt='o-', color='steelblue', capsize=3, markersize=4, label='Mean Acc $\pm$ Std')
        ax.fill_between(x, y_mean - y_err, y_mean + y_err, alpha=0.2, color='steelblue')
        
        ax.axvline(res['Tc_mean'], color='green', linestyle='-', label=f"Mean $T^*_c$: {res['Tc_mean']:.3f}")
        if true_tc is not None:
            ax.axvline(true_tc, color='red', linestyle='--', label=f"True $T_c$: {true_tc}")
            
        lines = [
            f"Quality Score: {res['metrics_stats'].get('score', {}).get('mean', 0.0):.2f}",
            f"Isolation Score: {res['metrics_stats'].get('isolation', {}).get('mean', 0.0):.2f}",
            f"Runs: {res['n_valid_runs']}"
        ]
        props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
        ax.text(0.05, 0.95, '\n'.join(lines), transform=ax.transAxes, fontsize=10, verticalalignment='top', bbox=props)

        ax.set_title('Coarse Scan (Repeated)')
        ax.set_xlabel("Assumed Critical Temperature ($T'_c$)")
        ax.set_ylabel('Accuracy (%)')
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right')
        ax_idx += 1

    if has_fine:
        res = load_scan_stats(dir_fine)
        x = res['x_common']
        y_mean = res['accs_mean']
        y_err = res['accs_std']
        
        ax = axes[ax_idx]
        ax.errorbar(x, y_mean, yerr=y_err, fmt='s-', color='firebrick', capsize=3, markersize=4, label='Mean Acc $\pm$ Std')
        ax.fill_between(x, y_mean - y_err, y_mean + y_err, alpha=0.2, color='firebrick')
        
        ax.axvline(res['Tc_mean'], color='green', linestyle='-', label=f"Mean $T^*_c$: {res['Tc_mean']:.4f}")
        if true_tc is not None:
            ax.axvline(true_tc, color='red', linestyle='--', label=f"True $T_c$: {true_tc}")
            
        lines = [
            f"Norm Curvature: {res['metrics_stats'].get('kappa_norm', {}).get('mean', 0.0):.2f}",
            f"Curvature: {res['metrics_stats'].get('kappa', {}).get('mean', 0.0):.2f}",
            f"Runs: {res['n_valid_runs']}"
        ]
        props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
        ax.text(0.05, 0.95, '\n'.join(lines), transform=ax.transAxes, fontsize=10, verticalalignment='top', bbox=props)

        ax.set_title('Fine Scan (Repeated)')
        ax.set_xlabel("Assumed Critical Temperature ($T'_c$)")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right')

    plt.tight_layout()
    plt.show()


# =============================================================================
# Terminal Table Printing Functions
# =============================================================================

def print_coarse_single_table(
    model_name: str, 
    hidden_dim: int | None = None, 
    results_dir: str | os.PathLike = './results'
) -> None:
    """Print terminal table of metrics for a single coarse scan."""
    prefix = _get_model_prefix(model_name, hidden_dim)
    filepath = _find_latest_single_run(results_dir, prefix, 'coarse')
    
    if not filepath:
        print(f"No coarse scan results found for {prefix}.")
        return

    data = load_confusion_results(filepath)
    metrics = coarse_scan_quality(data['temps'], data['accuracies'])

    print(f"\n{'='*50}")
    print(f" COARSE SCAN METRICS — Single Run: {prefix}")
    print(f"{'='*50}")
    print(f"{'Metric':<25} | {'Value':>15}")
    print(f"{'-'*50}")
    
    if metrics['Tc_estimate'] is None:
        print("No prominent peak found (flat curve).")
        return
        
    print(f"{'Est. Critical Temp (Tc)':<25} | {metrics['Tc_estimate']:>15.4f}")
    print(f"{'Coarse Scan Quality':<25} | {metrics['score']:>15.4f}")
    print(f"{'Isolation Score':<25} | {metrics['isolation']:>15.4f}")
    print(f"{'Number of Peaks':<25} | {metrics['n_peaks']:>15}")
    print(f"{'Dynamic Range (%)':<25} | {metrics['dynamic_range']:>15.4f}")
    print(f"{'Left Valley Acc (%)':<25} | {metrics['left_valley']:>15.4f}")
    print(f"{'Right Valley Acc (%)':<25} | {metrics['right_valley']:>15.4f}")
    print(f"{'='*50}\n")


def print_fine_single_table(
    model_name: str, 
    hidden_dim: int | None = None, 
    results_dir: str | os.PathLike = './results'
) -> None:
    """Print terminal table of metrics for a single fine scan."""
    prefix = _get_model_prefix(model_name, hidden_dim)
    filepath = _find_latest_single_run(results_dir, prefix, 'fine')
    
    if not filepath:
        print(f"No fine scan results found for {prefix}.")
        return

    data = load_confusion_results(filepath)
    metrics = fisher_fine_scan_v2(data['temps'], data['accuracies'])

    print(f"\n{'='*50}")
    print(f" FINE SCAN METRICS — Single Run: {prefix}")
    print(f"{'='*50}")
    print(f"{'Metric':<25} | {'Value':>15}")
    print(f"{'-'*50}")
    
    if metrics['Tc_estimate'] is None:
        print("No valid parabolic fit available.")
        return
        
    print(f"{'Est. Critical Temp (Tc)':<25} | {metrics['Tc_estimate']:>15.4f}")
    print(f"{'Curvature':<25} | {metrics['kappa']:>15.4f}")
    print(f"{'Normalized Score':<25} | {metrics['kappa_norm']:>15.4f}")
    print(f"{'Sigma Tc':<25} | {metrics['sigma_Tc']:>15.4f}")
    print(f"{'='*50}\n")


def print_coarse_repeated_table(
    model_name: str, 
    hidden_dim: int | None = None, 
    sessions_dir: str | os.PathLike = './sessions'
) -> None:
    """Print terminal table of aggregated metrics for repeated coarse scans."""
    session_prefix = _get_session_prefix(model_name, hidden_dim)
    dir_coarse = os.path.join(sessions_dir, f"{session_prefix}_coarse")

    if not os.path.isdir(dir_coarse):
        print(f"No repeated coarse session found for {session_prefix}.")
        return

    res = load_scan_stats(dir_coarse)
    m_stats = res['metrics_stats']

    print(f"\n{'='*55}")
    print(f" COARSE SCAN METRICS — Repeated Runs: {session_prefix}")
    print(f" Total valid runs: {res['n_valid_runs']}")
    print(f"{'='*55}")
    print(f"{'Metric':<25} | {'Mean':>10} | {'Std Dev':>10}")
    print(f"{'-'*55}")
    print(f"{'Est. Critical Temp (Tc)':<25} | {res['Tc_mean']:>10.4f} | {res['Tc_std']:>10.4f}")
    
    if 'score' in m_stats:
        print(f"{'Coarse Scan Quality':<25} | {m_stats['score']['mean']:>10.4f} | {m_stats['score']['std']:>10.4f}")
    if 'isolation' in m_stats:
        print(f"{'Isolation Score':<25} | {m_stats['isolation']['mean']:>10.4f} | {m_stats['isolation']['std']:>10.4f}")
    if 'n_peaks' in m_stats:
        print(f"{'Number of Peaks':<25} | {m_stats['n_peaks']['mean']:>10.2f} | {m_stats['n_peaks']['std']:>10.2f}")
    if 'dynamic_range' in m_stats:
        print(f"{'Dynamic Range (%)':<25} | {m_stats['dynamic_range']['mean']:>10.4f} | {m_stats['dynamic_range']['std']:>10.4f}")
    print(f"{'='*55}\n")


def print_fine_repeated_table(
    model_name: str, 
    hidden_dim: int | None = None, 
    sessions_dir: str | os.PathLike = './sessions'
) -> None:
    """Print terminal table of aggregated metrics for repeated fine scans."""
    session_prefix = _get_session_prefix(model_name, hidden_dim)
    dir_fine = os.path.join(sessions_dir, f"{session_prefix}_fine")

    if not os.path.isdir(dir_fine):
        print(f"No repeated fine session found for {session_prefix}.")
        return

    res = load_scan_stats(dir_fine)
    m_stats = res['metrics_stats']

    print(f"\n{'='*55}")
    print(f" FINE SCAN METRICS — Repeated Runs: {session_prefix}")
    print(f" Total valid runs: {res['n_valid_runs']}")
    print(f"{'='*55}")
    print(f"{'Metric':<25} | {'Mean':>10} | {'Std Dev':>10}")
    print(f"{'-'*55}")
    print(f"{'Est. Critical Temp (Tc)':<25} | {res['Tc_mean']:>10.4f} | {res['Tc_std']:>10.4f}")
    
    if 'kappa' in m_stats:
        print(f"{'Curvature':<25} | {m_stats['kappa']['mean']:>10.4f} | {m_stats['kappa']['std']:>10.4f}")
    if 'kappa_norm' in m_stats:
        print(f"{'Normalized Score':<25} | {m_stats['kappa_norm']['mean']:>10.4f} | {m_stats['kappa_norm']['std']:>10.4f}")
    if 'sigma_Tc' in m_stats:
        print(f"{'Sigma Tc':<25} | {m_stats['sigma_Tc']['mean']:>10.4f} | {m_stats['sigma_Tc']['std']:>10.4f}")
    print(f"{'='*55}\n")


def plot_Tc_std_vs_neurons(
    results: dict[str, dict[int, dict[str, Any]]] | dict[int, dict[str, Any]],
    metric: str = 'Tc_std',
    log_x: bool = False,
    log_y: bool = False,
    annotate_n_runs: bool = False,
    ax: tuple[plt.Axes, plt.Axes] | list[plt.Axes] | None = None,
) -> None:
    """Plot Tc stability metrics as a function of network width.
 
    Designed to directly consume the dictionaries returned by `fine_scan_stats`
    (or the equivalent `load_scan_stats` with a 'fine' session). Produces two
    side-by-side panels for each model family and each hidden-layer width:
 
    1. **Dispersion panel**: `metric` (by default 'Tc_std', the standard
       deviation of the parabolic Tc estimate across repeated fine-scan runs)
       plotted against the number of hidden neurons — useful to see whether
       increasing network capacity makes the Tc estimate more stable.
    2. **Mean panel**: the mean estimated Tc ('Tc_mean') plotted against the
       number of hidden neurons, with error bars given by the standard error
       of the mean ('Tc_sem') — useful to see whether the estimated critical
       temperature itself drifts with network width, and how significant
       that drift is. Note this panel always uses 'Tc_sem' for the error
       bars regardless of `metric`, since the SEM (not the raw std) is the
       statistically appropriate uncertainty on a mean value.
 
    Args:
        results: Either a nested mapping
            `{model_name: {n_neurons: fine_scan_result}}` to compare several
            model families on the same axes, or a flat mapping
            `{n_neurons: fine_scan_result}` for a single model family (the
            flat form is auto-detected from integer keys). Each
            `fine_scan_result` is the dict returned by `fine_scan_stats` or
            `load_scan_stats(save_dir)` on a 'fine' session, and must contain
            'Tc_mean', 'Tc_sem', the `metric` key (e.g. 'Tc_std'), and, if
            `annotate_n_runs=True`, 'n_valid_runs'.
        metric: Which key of the fine scan result dict to plot on the y-axis
            of the dispersion panel. Use 'Tc_std' (default) for the standard
            deviation of Tc across runs, or 'Tc_sem' for the standard error
            of the mean.
        log_x: Use a logarithmic (base-2) scale on the x-axis (neuron counts)
            of both panels.
        log_y: Use a logarithmic scale on the y-axis of the dispersion panel.
        annotate_n_runs: If True, annotate each point on both panels with the
            number of valid runs it was computed from (taken from
            'n_valid_runs').
        ax: A pair of existing matplotlib Axes `(ax_dispersion, ax_mean)` to
            draw on. If None, a new figure with two subplots is created and
            shown at the end of the call.
    """
    # Auto-detect the flat single-model form: {n_neurons: fine_scan_result}
    if results and all(isinstance(k, (int, np.integer)) for k in results.keys()):
        results = {'model': results}
 
    own_fig = ax is None
    if own_fig:
        fig1, ax1 = plt.subplots(figsize=(6.5, 5))
        fig2, ax2 = plt.subplots(figsize=(6.5, 5))
        axes = (ax1, ax2)
    else:
        axes = ax
        if len(axes) != 2:
            raise ValueError("`ax` must be a pair of Axes: (ax_dispersion, ax_mean).")
 
    ax_disp, ax_mean = axes[0], axes[1]
 
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X']
    colors = plt.cm.tab10.colors
 
    any_plotted = False
    for i, (model_name, per_neuron) in enumerate(results.items()):
        neurons = sorted(per_neuron.keys())
        color = 'darkgreen'
        marker = markers[i % len(markers)]
 
        # --- Dispersion panel ---
        disp_pairs = [(n, per_neuron[n].get(metric)) for n in neurons]
        disp_pairs = [(n, v) for n, v in disp_pairs if v is not None]
 
        if disp_pairs:
            n_disp, y_disp = zip(*disp_pairs)
            any_plotted = True
            ax_disp.plot(n_disp, y_disp, marker=marker, color=color, linestyle='--',
                         markersize=6, linewidth=1.5, label=model_name)
            if annotate_n_runs:
                for n, v in disp_pairs:
                    n_runs = per_neuron[n].get('n_valid_runs')
                    if n_runs is not None:
                        ax_disp.annotate(f"n={n_runs}", (n, v), textcoords="offset points",
                                        xytext=(0, 6), fontsize=8, ha='center', color=color)
        else:
            print(f"Warning: no valid '{metric}' values for model '{model_name}', skipping dispersion panel.")
 
        # --- Mean panel ---
        mean_triples = [(n, per_neuron[n].get('Tc_mean'), per_neuron[n].get('Tc_sem')) for n in neurons]
        mean_triples = [(n, m, e) for n, m, e in mean_triples if m is not None]
 
        if mean_triples:
            n_mean, y_mean, y_err = zip(*mean_triples)
            y_err = [e if e is not None else 0.0 for e in y_err]
            any_plotted = True
            ax_mean.errorbar(n_mean, y_mean, yerr=y_err, marker=marker, color=color, linestyle='--',
                             markersize=6, linewidth=1.5, capsize=3, label=model_name)
            if annotate_n_runs:
                for n, m in zip(n_mean, y_mean):
                    n_runs = per_neuron[n].get('n_valid_runs')
                    if n_runs is not None:
                        ax_mean.annotate(f"n={n_runs}", (n, m), textcoords="offset points",
                                        xytext=(0, 6), fontsize=8, ha='center', color=color)
        else:
            print(f"Warning: no valid 'Tc_mean' values for model '{model_name}', skipping mean panel.")
 
    if not any_plotted:
        print("No valid data to plot.")
        if own_fig:
            plt.close(fig1)
            plt.close(fig2)
        return
 
    if log_x:
        ax_disp.set_xscale('log', base=2)
        ax_mean.set_xscale('log', base=2)
    if log_y:
        ax_disp.set_yscale('log')
 
    disp_ylabel = "Std. Dev. of $T_c^*$" if metric == 'Tc_std' else f"{metric} of $T_c^*$"
    ax_disp.set_xlabel("Number of Hidden Neurons")
    ax_disp.set_ylabel(disp_ylabel)
    ax_disp.set_title("Dispersion of $T_c^*$")
    ax_disp.grid(True, alpha=0.3, which='both')
 
    ax_mean.set_xlabel("Number of Hidden Neurons")
    ax_mean.set_ylabel("Mean $T_c^*$")
    ax_mean.set_title(r"Mean $T_c^* \pm$ SEM")
    ax_mean.grid(True, alpha=0.3, which='both')
 
    if own_fig:
        fig1.tight_layout()
        fig2.tight_layout()
        plt.show()

_METRIC_LABELS: dict[str, str] = {
    'score': 'Quality Score',
    'isolation': 'Isolation Score',
    'n_peaks': 'Number of Peaks',
    'dynamic_range': 'Dynamic Range (%)',
    'kappa': r'Curvature $\kappa$',
    'kappa_norm': 'Normalized Fisher Score',
    'sigma_Tc': r'$\sigma_{T_c}$',
}


def plot_quality_metrics_vs_neurons(
    coarse_results: dict[str, dict[int, dict[str, Any]]] | dict[int, dict[str, Any]],
    fine_results: dict[str, dict[int, dict[str, Any]]] | dict[int, dict[str, Any]],
    coarse_metric: str = 'score',
    fine_metric: str = 'kappa_norm',
    use_error: bool = True,
    log_x: bool = False,
    annotate_n_runs: bool = False,
    ax: tuple[plt.Axes, plt.Axes] | list[plt.Axes] | None = None,
) -> None:
    """Plot coarse scan quality and fine scan Fisher metric vs. network width.
 
    Designed to directly consume the dictionaries returned by
    `coarse_scan_stats` and `fine_scan_stats` (or the equivalent
    `load_scan_stats` sessions), both of which expose an aggregated
    `metrics_stats` dict with 'mean'/'std'/'sem' for each tracked metric.
    Produces two side-by-side panels:
 
    1. **Coarse panel**: `coarse_metric` (default 'score', the combined
       isolation x peak-count-penalty quality score from
       `coarse_scan_quality`) plotted against the number of hidden neurons.
    2. **Fine panel**: `fine_metric` (default 'kappa_norm', the normalized
       Fisher score from `fisher_fine_scan_v2`) plotted against the number
       of hidden neurons.
 
    Args:
        coarse_results: Either a nested mapping
            `{model_name: {n_neurons: coarse_scan_result}}` to compare
            several model families on the same axes, or a flat mapping
            `{n_neurons: coarse_scan_result}` for a single model family (the
            flat form is auto-detected from integer keys). Each
            `coarse_scan_result` is the dict returned by `coarse_scan_stats`
            or `load_scan_stats(save_dir)` on a 'coarse' session, and must
            contain a 'metrics_stats' dict and, if `annotate_n_runs=True`,
            'n_valid_runs'.
        fine_results: Same structure as `coarse_results`, but built from
            `fine_scan_stats` or `load_scan_stats(save_dir)` on a 'fine'
            session.
        coarse_metric: Key within `coarse_scan_result['metrics_stats']` to
            plot in the coarse panel (e.g. 'score', 'isolation', 'n_peaks',
            'dynamic_range').
        fine_metric: Key within `fine_scan_result['metrics_stats']` to plot
            in the fine panel (e.g. 'kappa_norm', 'score', 'kappa',
            'sigma_Tc').
        use_error: If True, draw error bars using the metric's 'sem'
            (standard error across repeated runs) taken from
            `metrics_stats`.
        log_x: Use a logarithmic (base-2) scale on the x-axis (neuron
            counts) of both panels.
        annotate_n_runs: If True, annotate each point on both panels with
            the number of valid runs it was computed from (taken from
            'n_valid_runs').
        ax: A pair of existing matplotlib Axes `(ax_coarse, ax_fine)` to
            draw on. If None, a new figure with two subplots is created and
            shown at the end of the call.
    """
    def _normalize(results):
        if results and all(isinstance(k, (int, np.integer)) for k in results.keys()):
            return {'model': results}
        return results
 
    coarse_results = _normalize(coarse_results)
    fine_results = _normalize(fine_results)
 
    own_fig = ax is None
    if own_fig:
        fig1, ax1 = plt.subplots(figsize=(6.5, 5))
        fig2, ax2 = plt.subplots(figsize=(6.5, 5))
        axes = (ax1, ax2)
    else:
        axes = ax
        if len(axes) != 2:
            raise ValueError("`ax` must be a pair of Axes: (ax_coarse, ax_fine).")
 
    ax_coarse, ax_fine = axes[0], axes[1]
 
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X']
 
    def _plot_panel(ax_panel, results, metric_key, title, ylabel_text):
        plotted = False
        for i, (model_name, per_neuron) in enumerate(results.items()):
            neurons = sorted(per_neuron.keys())
            color = 'darkgreen'
            marker = markers[i % len(markers)]
 
            triples = []
            for n in neurons:
                m_stats = per_neuron[n].get('metrics_stats', {}).get(metric_key)
                if m_stats is None or m_stats.get('mean') is None:
                    continue
                triples.append((n, m_stats.get('mean'), m_stats.get('sem')))
 
            if not triples:
                print(f"Warning: no valid '{metric_key}' values for model '{model_name}', skipping.")
                continue
 
            n_vals, y_vals, y_errs = zip(*triples)
            plotted = True
 
            if use_error:
                y_errs = [e if e is not None else 0.0 for e in y_errs]
                ax_panel.errorbar(n_vals, y_vals, yerr=y_errs, marker=marker, color=color, linestyle='--',
                                  markersize=6, linewidth=1.5, capsize=3, label=model_name)
            else:
                ax_panel.plot(n_vals, y_vals, marker=marker, color=color, linestyle='--',
                              markersize=6, linewidth=1.5, label=model_name)
 
            if annotate_n_runs:
                for n, y in zip(n_vals, y_vals):
                    n_runs = per_neuron[n].get('n_valid_runs')
                    if n_runs is not None:
                        ax_panel.annotate(f"n={n_runs}", (n, y), textcoords="offset points",
                                         xytext=(0, 6), fontsize=8, ha='center', color=color)
 
        if log_x:
            ax_panel.set_xscale('log', base=2)
 
        ax_panel.set_xlabel("Number of Hidden Neurons")
        ax_panel.set_ylabel(ylabel_text)
        ax_panel.set_title(title)
        ax_panel.grid(True, alpha=0.3, which='both')
        
        return plotted
 
    plotted_coarse = _plot_panel(ax_coarse, coarse_results, coarse_metric,
                                  "Quality Score", "Quality Score")
    plotted_fine = _plot_panel(ax_fine, fine_results, fine_metric,
                                "Normalized Curvature", "Normalized Curvature")
 
    if not plotted_coarse and not plotted_fine:
        print("No valid data to plot.")
        if own_fig:
            plt.close(fig1)
            plt.close(fig2)
        return
 
    if own_fig:
        fig1.tight_layout()
        fig2.tight_layout()
        plt.show()
 
