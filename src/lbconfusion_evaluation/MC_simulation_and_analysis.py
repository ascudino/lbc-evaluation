"""Monte Carlo simulation of the 2D Ising model (Wolff cluster algorithm).

This module belongs to the "Monte Carlo simulation & dataset generation"
component of the Learning by Confusion project. It provides:

- A Numba-accelerated implementation of a single Wolff cluster sweep.
- An `IsingModel` class wrapping the physical system (lattice, temperature,
  spin configuration) and exposing simple methods to evolve it.
- A `generate_ising_dataset` function that uses `IsingModel` to produce and
  save a labeled dataset of equilibrium spin configurations at a given
  temperature. These datasets are later used to train the neural network
  classifiers in the confusion-training step.
- `analyze_ising_dataset` and `analyze_ising_dataset_bootstrap`, which load
  the saved datasets back and compute thermodynamic observables
  (magnetization, susceptibility) plus an estimate of the critical
  temperature Tc, with or without a bootstrap uncertainty on Tc.
- `plot_bootstrap_result` to visualize the magnetization and susceptibility 
  curves alongside the estimated critical temperature.

Physics background:
    The 2D Ising model is defined on an L x L square lattice with periodic
    boundary conditions, spins s_i = +-1, and Hamiltonian
        H = -J * sum_{<i,j>} s_i * s_j
    Here we work in units where J = 1 and k_B = 1, so the only relevant
    parameter left is the (dimensionless) temperature T. Wolff's algorithm
    flips whole clusters of aligned spins at once, which drastically
    reduces critical slowing down near the critical temperature compared
    to single-spin-flip algorithms (e.g. Metropolis).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from numba import njit
import matplotlib.pyplot as plt

__all__ = [
    "IsingModel",
    "generate_ising_dataset",
    "analyze_ising_dataset",
    "analyze_ising_dataset_bootstrap",
    "plot_bootstrap_result",
]


@njit
def _wolff_cluster_sweep(grid: np.ndarray, L: int, flip_probability: float) -> None:
    """Perform one Wolff-algorithm sweep on a 2D Ising lattice, in place.

    A "sweep" here means growing and flipping successive Wolff clusters
    until the cumulative number of flipped spins reaches L*L (i.e., on
    average every spin has been touched once), which keeps the notion of
    a "sweep" comparable to a standard Metropolis sweep.

    Note:
        This function is JIT-compiled with Numba and mutates `grid` in
        place (Numba arrays are passed by reference), so it returns
        nothing. It is an internal helper: use `IsingModel.wolff_sweep`
        instead of calling this directly.

    Args:
        grid: (L, L) int8 array of spins (+1 / -1). Modified in place.
        L: Linear size of the square lattice.
        flip_probability: Probability of adding a neighboring aligned
            spin to the growing cluster, p = 1 - exp(-2J / (k_B T)).
    """
    n_spins = L * L
    flipped_spins = 0

    while flipped_spins < n_spins:
        # 1. Pick a random seed spin.
        x = np.random.randint(0, L)
        y = np.random.randint(0, L)
        seed_spin = grid[x, y]

        # Numba is fastest with plain lists of scalars: keep x and y
        # coordinates in two separate stacks instead of a list of tuples.
        stack_x = [x]
        stack_y = [y]

        visited = np.zeros((L, L), dtype=np.bool_)
        visited[x, y] = True

        cluster_size = 0

        # 2. Grow the cluster.
        while len(stack_x) > 0:
            cx = stack_x.pop()
            cy = stack_y.pop()

            # Flip the spin as soon as it enters the cluster: this avoids
            # building and applying a boolean mask over the whole lattice
            # at the end.
            grid[cx, cy] = -seed_spin
            cluster_size += 1

            # Check the 4 neighbors explicitly (faster than a loop under
            # Numba, since it avoids building small intermediate lists).

            # Right
            nx, ny = (cx + 1) % L, cy
            if not visited[nx, ny] and grid[nx, ny] == seed_spin:
                if np.random.rand() < flip_probability:
                    stack_x.append(nx)
                    stack_y.append(ny)
                    visited[nx, ny] = True

            # Left
            nx, ny = (cx - 1) % L, cy
            if not visited[nx, ny] and grid[nx, ny] == seed_spin:
                if np.random.rand() < flip_probability:
                    stack_x.append(nx)
                    stack_y.append(ny)
                    visited[nx, ny] = True

            # Down
            nx, ny = cx, (cy + 1) % L
            if not visited[nx, ny] and grid[nx, ny] == seed_spin:
                if np.random.rand() < flip_probability:
                    stack_x.append(nx)
                    stack_y.append(ny)
                    visited[nx, ny] = True

            # Up
            nx, ny = cx, (cy - 1) % L
            if not visited[nx, ny] and grid[nx, ny] == seed_spin:
                if np.random.rand() < flip_probability:
                    stack_x.append(nx)
                    stack_y.append(ny)
                    visited[nx, ny] = True

        flipped_spins += cluster_size


class IsingModel:
    """A 2D Ising lattice evolved with the Wolff cluster algorithm.

    Attributes:
        L: Linear size of the square lattice (L x L spins).
        N: Total number of spins, L * L.
        T: Temperature (in units where J = 1, k_B = 1).
        probability: Wolff flip probability, 1 - exp(-2 / T).
        grid: Current (L, L) spin configuration, entries in {-1, +1}.
    """

    def __init__(self, L: int, T: float) -> None:
        """Initialize a random spin configuration at temperature T.

        Args:
            L: Linear size of the square lattice.
            T: Temperature of the system.
        """
        self.L = L
        self.N = L * L
        self.T = T
        self.probability = 1.0 - np.exp(-2.0 / self.T)
        self.grid = np.random.choice(np.array([-1, 1], dtype=np.int8), size=(L, L))

    def wolff_sweep(self) -> None:
        """Perform a single Wolff sweep on the current configuration."""
        # `grid` is a numpy array, so Numba updates it in place (by reference).
        _wolff_cluster_sweep(self.grid, self.L, self.probability)

    def thermalize(self, sweeps: int = 100) -> None:
        """Run several sweeps with no data collection, to reach equilibrium.

        Args:
            sweeps: Number of Wolff sweeps to perform.
        """
        for _ in range(sweeps):
            self.wolff_sweep()


def generate_ising_dataset(
    L: int,
    T: float,
    num_samples: int = 10000,
    save_folder: str | os.PathLike = "./ising_data",
    equilibration_sweeps: int = 100,
    decorrelation_sweeps_range: tuple[int, int] = (15, 26),
) -> Path:
    """Generate and save a dataset of equilibrium Ising configurations.

    The model is first thermalized, then, for each sample, evolved with a
    random number of additional sweeps (to reduce correlation between
    consecutive samples) before the configuration is stored. Each stored
    sample is randomly spin-flipped (grid -> -grid) with probability 0.5,
    which is a valid symmetry of the Ising Hamiltonian and effectively
    doubles the diversity of the dataset without introducing any bias.

    Args:
        L: Linear size of the square lattice.
        T: Temperature at which the dataset is generated.
        num_samples: Number of spin configurations to generate.
        save_folder: Directory where the .npz file will be saved
            (created automatically if it does not already exist).
        equilibration_sweeps: Number of sweeps used to thermalize the
            system before collecting any sample.
        decorrelation_sweeps_range: (min, max) range (min inclusive, max
            exclusive) from which the number of sweeps between two
            consecutive collected samples is drawn uniformly at random.

    Returns:
        Path to the saved .npz file. The file contains the arrays
        "samples" (shape (num_samples, L, L), dtype int8), "L" and "T".
    """
    save_folder = Path(save_folder)
    save_folder.mkdir(parents=True, exist_ok=True)

    print(f"Generating dataset for L={L}, T={T}... ", end="", flush=True)

    model = IsingModel(L, T)
    model.thermalize(sweeps=equilibration_sweeps)

    # Pre-allocate the full array instead of appending to a list: this
    # avoids the memory overhead/spikes of growing a Python list of
    # arrays and converting it at the end.
    dataset = np.empty((num_samples, L, L), dtype=np.int8)

    low, high = decorrelation_sweeps_range
    for i in range(num_samples):
        model.thermalize(sweeps=np.random.randint(low, high))

        if np.random.rand() < 0.5:
            dataset[i] = -model.grid
        else:
            dataset[i] = model.grid

    filename = save_folder / f"ising_L{L}_T{T:.3f}.npz"
    np.savez_compressed(filename, samples=dataset, L=L, T=T)

    print(f"done! Saved to {filename}")
    return filename


# =============================================================================
# Dataset analysis: thermodynamic observables and critical temperature
# =============================================================================

def _fit_critical_temperature_parabola(
    temperatures: np.ndarray,
    susceptibility: np.ndarray,
    half_window: int = 3,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Estimate the critical temperature via a local parabolic fit.

    Locates the discrete maximum of `susceptibility` and fits a parabola
    chi(T) = a*T^2 + b*T + c to the points in a window around it. The
    temperature at the parabola's vertex, T = -b / (2a), is returned as a
    continuous estimate of Tc, refining the discrete grid resolution.

    If there are not enough points for a fit, or the fit is not concave
    (a >= 0, so the vertex would be a minimum, not a maximum), this falls
    back to the discrete maximum instead.

    Args:
        temperatures: 1D array of temperatures, matching `susceptibility`
            index by index.
        susceptibility: 1D array of susceptibility values.
        half_window: Number of points taken on each side of the discrete
            maximum for the parabolic fit (so the fit uses up to
            2 * half_window + 1 points). 

    Returns:
        A tuple (Tc, coeffs, T_window):
            Tc: estimated critical temperature.
            coeffs: the [a, b, c] parabola coefficients from
                `np.polyfit`, or None if no fit was performed.
            T_window: the temperatures used in the fit, or None.
    """
    idx_max = np.argmax(susceptibility)
    Tc_discrete = temperatures[idx_max]

    start = max(0, idx_max - half_window)
    end = min(len(temperatures), idx_max + half_window + 1)
    T_window = temperatures[start:end]
    chi_window = susceptibility[start:end]

    if len(T_window) < 3:
        return Tc_discrete, None, None

    coeffs = np.polyfit(T_window, chi_window, 2)
    a, b, _c = coeffs
    if a < 0:  # Concave-down parabola: the vertex is a maximum.
        return -b / (2 * a), coeffs, T_window

    # Fit is not concave: fall back to the safer discrete estimate.
    return Tc_discrete, None, None


def analyze_ising_dataset(
    L: int,
    temperatures,
    data_folder: str | os.PathLike = "./ising_data",
    parabola_half_window: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None, np.ndarray | None, np.ndarray | None]:
    """Compute magnetization and susceptibility from saved Ising datasets.

    For each requested temperature, loads the dataset saved by
    `generate_ising_dataset`, computes the per-configuration
    magnetization, and derives the mean absolute magnetization <|m|> and
    the susceptibility chi = (N / T) * (<m^2> - <|m|>^2). Each dataset is
    processed and discarded before loading the next one, to keep memory
    usage low for large lattices and/or many temperatures.

    The critical temperature is then estimated via
    `_fit_critical_temperature_parabola`.

    Args:
        L: Linear size of the lattice (must match the saved datasets).
        temperatures: Iterable of temperatures to analyze. For each one, a
            file "ising_L{L}_T{T:.3f}.npz" is expected in `data_folder`.
        data_folder: Directory containing the datasets generated by
            `generate_ising_dataset`.
        parabola_half_window: Half-window used for the local parabolic
            fit around the susceptibility peak.

    Returns:
        A tuple (temperatures_used, mean_abs_magnetization, susceptibility,
        Tc_continuous, fit_coeffs, fit_temperature_window). If no dataset
        was found for any of the requested temperatures, the last three
        elements are None and the first three are empty arrays.
    """
    print(f"Starting analysis for L={L}...")

    n_spins = L * L
    data_folder = Path(data_folder)

    mean_abs_magnetization = []
    susceptibility = []
    temperatures_used = []

    for T in temperatures:
        filename = data_folder / f"ising_L{L}_T{T:.3f}.npz"
        if not filename.exists():
            print(f"Warning: file not found -> {filename}")
            continue

        with np.load(filename) as data:
            samples = data["samples"]

        # Magnetization per configuration, m in [-1, 1].
        m = samples.sum(axis=(1, 2), dtype=np.float32) / n_spins
        mean_abs_m = np.mean(np.abs(m))
        mean_m_sq = np.mean(m ** 2)
        chi = (n_spins / T) * (mean_m_sq - mean_abs_m ** 2)

        mean_abs_magnetization.append(mean_abs_m)
        susceptibility.append(chi)
        temperatures_used.append(T)

        # Free the (potentially large) raw samples before the next file.
        del samples, m

    temperatures_used = np.array(temperatures_used)
    susceptibility = np.array(susceptibility)
    mean_abs_magnetization = np.array(mean_abs_magnetization)

    if len(susceptibility) == 0:
        print("No data was processed.")
        return temperatures_used, mean_abs_magnetization, susceptibility, None, None, None

    Tc, coeffs, T_window = _fit_critical_temperature_parabola(
        temperatures_used, susceptibility, half_window=parabola_half_window
    )

    print("Analysis complete!")
    print(f"Discrete Tc (grid resolution):    {temperatures_used[np.argmax(susceptibility)]:.4f}")
    print(f"Continuous Tc (interpolated fit):  {Tc:.4f}")

    return temperatures_used, mean_abs_magnetization, susceptibility, Tc, coeffs, T_window


def analyze_ising_dataset_bootstrap(
    L: int,
    temperatures,
    data_folder: str | os.PathLike = "./ising_data",
    n_bootstrap: int = 500,
    parabola_half_window: int = 2,
):
    """Compute Ising observables and bootstrap the uncertainty on Tc.

    Behaves like `analyze_ising_dataset`, but additionally estimates the
    statistical uncertainty on the critical temperature via bootstrap
    resampling of the per-configuration magnetizations: for each of
    `n_bootstrap` iterations, the samples at every temperature are
    resampled with replacement, the susceptibility curve is recomputed,
    and a new Tc estimate is extracted. The standard deviation of these
    estimates is reported as the uncertainty on Tc.

    Note:
        Unlike `analyze_ising_dataset`, this function keeps the full
        per-temperature magnetization array in memory (needed to resample
        it), so its memory usage is higher.

    Args:
        L: Linear size of the lattice (must match the saved datasets).
        temperatures: Iterable of temperatures to analyze.
        data_folder: Directory containing the datasets generated by
            `generate_ising_dataset`.
        n_bootstrap: Number of bootstrap resampling iterations.
        parabola_half_window: Half-window used for the local parabolic
            fit around the susceptibility peak.

    Returns:
        A tuple (temperatures_used, mean_abs_magnetization, susceptibility,
        Tc_central, Tc_std, fit_coeffs, fit_temperature_window,
        Tc_bootstrap_samples), or None if no dataset was found for any of
        the requested temperatures.
        - Tc_central: Tc estimated from the full (non-resampled) data.
        - Tc_std: standard deviation of the bootstrap Tc estimates.
        - Tc_bootstrap_samples: array of the `n_bootstrap` Tc estimates.
    """
    print(f"Starting bootstrap analysis (B={n_bootstrap}) for L={L}...")

    n_spins = L * L
    data_folder = Path(data_folder)
    magnetizations = {}
    temperatures_used = []

    # --- Step 1: load datasets, pre-compute per-sample magnetization ---
    for T in temperatures:
        filename = data_folder / f"ising_L{L}_T{T:.3f}.npz"
        if not filename.exists():
            print(f"Warning: file not found -> {filename}")
            continue

        with np.load(filename) as data:
            samples = data["samples"]

        magnetizations[T] = samples.sum(axis=(1, 2), dtype=np.float32) / n_spins
        temperatures_used.append(T)

        del samples

    temperatures_used = np.array(temperatures_used)
    if len(temperatures_used) == 0:
        print("No data was found.")
        return None

    # --- Step 2: central estimate, using all original samples ---
    mean_abs_magnetization = []
    susceptibility = []
    for T in temperatures_used:
        m = magnetizations[T]
        mean_abs_m = np.mean(np.abs(m))
        mean_m_sq = np.mean(m ** 2)
        chi = (n_spins / T) * (mean_m_sq - mean_abs_m ** 2)

        mean_abs_magnetization.append(mean_abs_m)
        susceptibility.append(chi)

    mean_abs_magnetization = np.array(mean_abs_magnetization)
    susceptibility = np.array(susceptibility)

    Tc_central, fit_coeffs, fit_T_window = _fit_critical_temperature_parabola(
        temperatures_used, susceptibility, half_window=parabola_half_window
    )

    # --- Step 3: bootstrap resampling ---
    print(f"Running {n_bootstrap} bootstrap resamplings...")
    Tc_bootstrap_samples = []

    for _ in range(n_bootstrap):
        chi_resampled = []
        for T in temperatures_used:
            m_original = magnetizations[T]
            n_samples = len(m_original)

            # Resample with replacement (e.g. [0,1,2,3,4] -> [1,1,4,2,1]).
            resampled_indices = np.random.randint(0, n_samples, size=n_samples)
            m_resampled = m_original[resampled_indices]

            mean_abs_m_b = np.mean(np.abs(m_resampled))
            mean_m_sq_b = np.mean(m_resampled ** 2)
            chi_b = (n_spins / T) * (mean_m_sq_b - mean_abs_m_b ** 2)
            chi_resampled.append(chi_b)

        Tc_b, _, _ = _fit_critical_temperature_parabola(
            temperatures_used, np.array(chi_resampled), half_window=parabola_half_window
        )
        Tc_bootstrap_samples.append(Tc_b)

    Tc_bootstrap_samples = np.array(Tc_bootstrap_samples)
    Tc_std = np.std(Tc_bootstrap_samples)

    print("Analysis complete!")
    print(f"Estimated Tc: {Tc_central:.5f} +/- {Tc_std:.5f}")

    return (
        temperatures_used,
        mean_abs_magnetization,
        susceptibility,
        Tc_central,
        Tc_std,
        fit_coeffs,
        fit_T_window,
        Tc_bootstrap_samples,
    )

def plot_bootstrap_result(
    T_val: np.ndarray, 
    mag: np.ndarray, 
    chi: np.ndarray, 
    Tc_central: float, 
    Tc_std: float, 
    coeffs: np.ndarray | None = None, 
    T_win: np.ndarray | None = None
) -> None:
    """Plot magnetization and susceptibility with the estimated critical temperature.

    Displays a two-panel figure showing the mean absolute magnetization
    and the susceptibility as a function of temperature. Includes visual
    indicators for the central estimate of the critical temperature (Tc)
    and its uncertainty, alongside the theoretical Tc value.

    Args:
        T_val: 1D array of analyzed temperatures.
        mag: 1D array of mean absolute magnetization.
        chi: 1D array of susceptibility.
        Tc_central: Central estimate of the critical temperature.
        Tc_std: Bootstrap standard deviation of the critical temperature.
        coeffs: Optional coefficients of the parabolic fit for susceptibility.
        T_win: Optional temperature window used for the parabolic fit.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    Tc_theory = 2.269 
    
    Tc_label = rf'Estimated Tc: ${Tc_central:.4f} \pm {Tc_std:.4f}$'
    
    # --- MAGNETIZATION PLOT  ---
    ax1.plot(T_val, mag, 'o-', color='blue', label=r'$\langle |m| \rangle$', markersize=4)
    ax1.axvline(x=Tc_central, color='red', linestyle='--', label=Tc_label)
    
    ax1.axvspan(Tc_central - Tc_std, Tc_central + Tc_std, color='red', alpha=0.2)
    ax1.axvline(x=Tc_theory, color='green', linestyle=':', label='Tc theory')
    ax1.set_xlabel('Temperature (T)')
    ax1.set_ylabel(r'Absolut magnetization $\langle |m| \rangle$')
    ax1.set_title('Magnetization')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # --- SUSCEPTIBILITY PLOT  ---
    ax2.plot(T_val, chi, 's', color='orange', label='Raw data', markersize=5)
    ax2.plot(T_val, chi, '-', color='orange', alpha=0.3) 
    
    if coeffs is not None and T_win is not None:
        T_fine = np.linspace(T_win[0], T_win[-1], 100)
        chi_fine = np.polyval(coeffs, T_fine)
        ax2.plot(T_fine, chi_fine, color='purple', linewidth=2, label='Local parabolic fit')

    ax2.axvline(x=Tc_central, color='red', linestyle='--', label=Tc_label)
    ax2.axvspan(Tc_central - Tc_std, Tc_central + Tc_std, color='red', alpha=0.2)
    ax2.axvline(x=Tc_theory, color='green', linestyle=':', label='Tc theory')
    
    ax2.set_xlabel('Temperature (T)')
    ax2.set_ylabel(r'Susceptibility $\chi$')
    ax2.set_title('Susceptibility')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.show()