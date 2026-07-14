"""Neural network training module for the Learning by Confusion approach.

This module belongs to the "Confusion Training" component of the project.
It provides the necessary tools to train neural networks on phase transition
datasets to extract the critical temperature (Tc) without a priori knowledge
of the labels.

It includes:
- `IsingDataset`: A PyTorch Dataset that efficiently loads and serves
  the Monte Carlo generated spin configurations.
- `EarlyStopping`: A utility class to halt training when validation metrics
  stop improving, maintaining the best model state in RAM.
- `confusion_scheme`: The core routine executing a single Learning by
  Confusion scan across a set of assumed critical temperatures.
- `coarse_scan_stats` and `fine_scan_stats`: Statistical aggregators that
  perform multiple independent runs of the confusion scheme to estimate Tc
  with a reliable uncertainty, supporting checkpoints and resume capabilities.
- Various I/O helpers for handling metadata and saving results.

Note:
    Global LbC evaluation metrics (such as the peak isolation score or the
    Fisher fine scan evaluation) are imported from the separate `metrics.py`
    module.
"""

from __future__ import annotations

import os
import gc
import json
import time
import copy
import datetime
from typing import Callable, Any

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, random_split

# =============================================================================
# IMPORTANT: Import LbC specific metrics from the separate metrics module
# =============================================================================
from .metrics import coarse_scan_quality, fisher_fine_scan_v2

__all__ = [
    "IsingDataset",
    "EarlyStopping",
    "accuracy",
    "assign_label",
    "build_confusion_temps",
    "get_loaders_with_seed",
    "confusion_scheme",
    "coarse_scan_stats",
    "fine_scan_stats",
    "load_coarse_Tc_values",
    "load_scan_stats",
    "load_confusion_results",
]


class IsingDataset(Dataset):
    """PyTorch Dataset for loading 2D Ising model configurations.

    This class loads multiple `.npz` files (one for each temperature),
    concatenates them into a single continuous dataset, and casts them
    into PyTorch tensors.

    Attributes:
        grids: A (N, L, L) tensor containing all spin configurations.
        L: A 1D tensor containing the lattice size for each sample.
        T: A 1D tensor containing the temperature for each sample.
        length: Total number of samples in the dataset.
    """

    def __init__(self, L: int, temps: list[float] | np.ndarray, data_folder: str | os.PathLike = './ising_data'):
        """Initialize the dataset by loading arrays from disk.

        Args:
            L: Linear size of the square lattice.
            temps: Iterable of temperatures to load.
            data_folder: Directory containing the .npz files.
        """
        filenames = []
        n_samples_list = []

        temp_L = []
        temp_T = []

        for T in temps:
            filename = os.path.join(data_folder, f"ising_L{L}_T{T:.3f}.npz")
            if not os.path.exists(filename):
                print(f"Warning: File not found -> {filename}")
                continue
            with np.load(filename) as data:
                n_samples = len(data['samples'])
                temp_L.append(np.full(n_samples, data['L']))
                temp_T.append(np.full(n_samples, data['T']))
            filenames.append(filename)
            n_samples_list.append(n_samples)

        self.L = torch.from_numpy(np.concatenate(temp_L))
        self.T = torch.from_numpy(np.concatenate(temp_T)).float()
        self.length = int(sum(n_samples_list))

        offsets = np.cumsum([0] + n_samples_list)
        all_grids = np.empty((self.length, L, L), dtype=np.int8)
        for i, filename in enumerate(filenames):
            start, end = offsets[i], offsets[i + 1]
            with np.load(filename) as data:
                all_grids[start:end] = data['samples']
        self.grids = torch.from_numpy(all_grids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retrieve a single sample from the dataset.

        Args:
            idx: Index of the sample.

        Returns:
            A tuple `(grid, temp, L)` where `grid` has a channel dimension
            added (shape: (1, L, L)), suitable for convolutional networks.
        """
        tensor_grid = self.grids[idx].float().unsqueeze(0)
        tensor_temp = self.T[idx]
        tensor_L = self.L[idx]

        return tensor_grid, tensor_temp, tensor_L

    def __len__(self) -> int:
        """Return the total number of samples."""
        return self.length


class EarlyStopping:
    """Early stops the training if validation metric stops improving.

    Credit:
        This code is adapted from: https://github.com/Bjarten/early-stopping-pytorch
        Copyright (c) 2018 Bjarte Mehus Sunde under MIT License.
        To see the full license, consult the NOTICE.txt file on the original
        GitHub repository.    

    Instead of repeatedly writing to disk, this implementation keeps the
    best model state in RAM using `copy.deepcopy`, minimizing I/O overhead
    during intensive grid searches.

    Attributes:
        patience: Number of epochs to wait for improvement.
        delta: Minimum change required to qualify as an improvement.
        verbose: Whether to print improvement messages.
        path: Optional filepath to save the model checkpoint to disk.
    """

    def __init__(self, patience: int = 5, delta: float = 0.0, verbose: bool = False, path: str | None = None):
        """Initialize the EarlyStopping instance."""
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.path = path
        self.counter = 0
        self.best_score: float | None = None
        self.early_stop = False
        self.best_state_dict: dict | None = None

    def __call__(self, val_metric: float, model: nn.Module) -> None:
        """Check if the validation metric has improved and update counters.

        Args:
            val_metric: The current epoch's validation loss/metric.
            model: The PyTorch model being trained.
        """
        if self.best_score is None:
            self.best_score = val_metric
            self.save_checkpoint(model)
        elif val_metric > self.best_score - self.delta:
            self.counter += 1
            if self.verbose:
                print(f'Epochs without improvement: {self.counter}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_metric
            self.save_checkpoint(model)
            self.counter = 0

    def save_checkpoint(self, model: nn.Module) -> None:
        """Save the best model state.

        Args:
            model: The current model state to be saved.
        """
        self.best_state_dict = copy.deepcopy(model.state_dict())
        if self.path is not None:
            torch.save(self.best_state_dict, self.path)


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Compute classification accuracy from raw logits.

    Args:
        logits: Raw, unnormalized predictions from the model.
        y: True binary labels.

    Returns:
        The accuracy as a percentage (0.0 to 100.0).
    """
    pred = (logits > 0).float()
    return (pred == y).float().mean().item() * 100.0


def assign_label(batch_temp: torch.Tensor, guess_Tc: float = 2.27) -> torch.Tensor:
    """Assign artificial phase labels based on an assumed critical temperature.

    Args:
        batch_temp: Tensor containing the true temperatures of the batch.
        guess_Tc: The assumed critical temperature threshold.

    Returns:
        A tensor of binary labels (0 for ordered, 1 for disordered).
    """
    return (batch_temp > guess_Tc).float().unsqueeze(1)


def build_confusion_temps(data_temp: list[float] | np.ndarray) -> list[float]:
    """Generate the array of guess temperatures for the confusion scan.

    Given the sorted discrete temperatures available in the dataset,
    this function computes the midpoints between them to be used as
    assumed critical temperatures (guess_Tc).

    Args:
        data_temp: Array of temperatures present in the dataset.

    Returns:
        A list of midpoint temperatures.
    """
    data_temp = np.array(sorted(data_temp))
    confusion_temp = (data_temp[:-1] + data_temp[1:]) / 2.0
    return confusion_temp.tolist()


def get_loaders_with_seed(
    dataset: Dataset,
    batch_size: int = 128,
    debug_mode: bool = True,
    seed: int = 42
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create reproducible DataLoaders by splitting the loaded dataset.

    To avoid re-reading disk files repeatedly, this function expects the
    dataset to be already loaded in RAM. It forces `num_workers=0` to
    prevent unnecessary multi-processing overhead and memory duplication.

    Args:
        dataset: The pre-loaded PyTorch Dataset.
        batch_size: Batch size for the loaders.
        debug_mode: If True, uses only 10% of the dataset for fast testing.
        seed: Random seed for the dataset train/val/test split.

    Returns:
        A tuple of (train_loader, val_loader, test_loader).
    """
    data = dataset
    generator = torch.Generator().manual_seed(seed)

    if debug_mode:
        n_debug = int(0.1 * len(data))
        data, _ = random_split(data, [n_debug, len(data) - n_debug], generator=generator)

    total_size = len(data)
    train_size = int(0.7 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size

    train_set, val_set, test_set = random_split(
        data, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(seed)
    )

    loader_kwargs = dict(batch_size=batch_size, num_workers=0, pin_memory=False, drop_last=True)

    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader


def confusion_scheme(
    model_builder: Callable[[], nn.Module],
    data_temp: list[float] | np.ndarray,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    scan: str = 'coarse',
    guess_Tc: float | None = None,
    fine_window: float = 0.3,
    save_results: bool = False,
    results_dir: str | os.PathLike = './results',
    lr: float = 3e-4,
    weight_decay: float = 1e-6,
    batch_size: int = 128
) -> tuple[list[float], list[float]]:
    """Execute a single Learning by Confusion scan.

    Trains independent neural networks, each assuming a different critical
    temperature threshold (`guess_Tc`), and records the test accuracy
    achieved by each model. The central peak of this W-shape curve suggests the
    true underlying critical temperature.

    Args:
        model_builder: A callable returning a new, uninitialized PyTorch model.
        data_temp: Array of physical temperatures present in the dataset.
        train_loader: DataLoader for the training split.
        val_loader: DataLoader for the validation split.
        test_loader: DataLoader for the test split.
        scan: Type of scan ('coarse' for wide exploration, 'fine' for local
            zooming, or 'full' for the entire grid).
        guess_Tc: Assumed central temperature (required if scan='fine').
        fine_window: Temperature window around `guess_Tc` to explore during a fine scan.
        save_results: Whether to save the raw accuracy curve to a txt file.
        results_dir: Directory where the raw txt results will be saved.
        lr: Learning rate for the Adam optimizer.
        weight_decay: Weight decay for the Adam optimizer.
        batch_size: Batch size used (mainly recorded for metadata purposes).

    Returns:
        A tuple `(confusion_temps, confusion_accuracies)` containing the
        evaluated assumption temperatures and their resulting test accuracies.
    """
    model_name = _get_model_name(model_builder)
    all_confusion_temps = build_confusion_temps(data_temp)

    if scan == 'coarse':
        confusion_temps = all_confusion_temps[::4]
    elif scan == 'fine':
        if guess_Tc is None:
            raise ValueError("For fine scan, a 'guess_Tc' assumption must be provided.")
        confusion_temps = [t for t in all_confusion_temps if abs(t - guess_Tc) <= fine_window]
    elif scan == 'full':
        confusion_temps = all_confusion_temps
    else:
        raise ValueError(f"scan must be 'coarse', 'fine' or 'full', got '{scan}'.")

    if not confusion_temps:
        raise ValueError(f"The fine_window ({fine_window}) is too narrow to find any dataset temperatures around {guess_Tc}.")
    confusion_accuracies = []

    for guess_Tc_i in confusion_temps:
        print(f"Training with T_c assumption: {float(guess_Tc_i):.3f}")

        model = model_builder()
        EPOCHS = 100
        early_stopping = EarlyStopping(patience=15, verbose=False)
        loss_function = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        training_start = time.time()

        for epoch in range(EPOCHS):
            model.train()
            for grid_train, temp_train, _ in train_loader:
                z_pred = model(grid_train)
                y_true = assign_label(temp_train, guess_Tc_i)
                loss = loss_function(z_pred, y_true)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()
            validation_loss = 0.0

            with torch.no_grad():
                for grid_val, temp_val, _ in val_loader:
                    z_pred = model(grid_val)
                    y_true = assign_label(temp_val, guess_Tc_i)
                    loss = loss_function(z_pred, y_true)
                    validation_loss += loss.item()

                early_stopping(validation_loss / len(val_loader), model)

                if early_stopping.early_stop:
                    elapsed = time.time() - training_start
                    print(f"Early stopping triggered. "
                          f"Completed epochs: {epoch + 1}/{EPOCHS}  |  "
                          f"Elapsed time: {elapsed:.1f}s")
                    break
        else:
            elapsed = time.time() - training_start
            print(f"Training completed without early stopping. "
                  f"Completed epochs: {EPOCHS}/{EPOCHS}  |  "
                  f"Elapsed time: {elapsed:.1f}s")

        model.load_state_dict(early_stopping.best_state_dict)

        test_acc = 0.0
        with torch.no_grad():
            for grid_test, temp_test, _ in test_loader:
                z_pred = model(grid_test)
                y_true = assign_label(temp_test, guess_Tc_i)
                test_acc += accuracy(z_pred, y_true)

            test_acc = test_acc / len(test_loader)
            confusion_accuracies.append(test_acc)
            print(f"Test accuracy: {float(test_acc):.2f}%\n")

    if save_results:
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{model_name}_{scan}_{timestamp}.txt"
        filepath = os.path.join(results_dir, filename)

        _save_confusion_results(
            filepath=filepath, confusion_temps=confusion_temps, accuracies=confusion_accuracies,
            scan=scan, guess_Tc=guess_Tc, fine_window=fine_window, model_name=model_name,
            lr=lr, weight_decay=weight_decay, batch_size=batch_size,
            train_loader=train_loader, val_loader=val_loader, test_loader=test_loader, data_temp=data_temp
        )
        print(f"Results saved in: {filepath}")

    return confusion_temps, confusion_accuracies


# =============================================================================
# Aggregation & Statistics Loops
# =============================================================================

def coarse_scan_stats(
    model_builder: Callable[[], nn.Module],
    full_dataset: Dataset,
    L: int,
    data_temp: list[float] | np.ndarray,
    n_runs: int = 10,
    batch_size: int = 128,
    lr: float = 3e-4,
    weight_decay: float = 1e-6,
    resplit: bool = True,
    debug_mode: bool = False,
    base_seed: int = 42,
    save_dir: str | os.PathLike | None = None,
) -> dict[str, Any]:
    """Execute multiple iterations of the coarse scan to extract statistics.

    Args:
        model_builder: Callable generating a PyTorch model.
        full_dataset: Pre-loaded IsingDataset instance.
        L: Linear size of the lattice.
        data_temp: Array of true physical temperatures.
        n_runs: Number of independent iterations to run.
        batch_size: Batch size for training.
        lr: Learning rate.
        weight_decay: Optimizer weight decay.
        resplit: Whether to re-shuffle the dataset split for every run.
        debug_mode: If True, uses a subset of data.
        base_seed: Starting random seed.
        save_dir: Folder to save checkpoints, allowing resume capabilities.

    Returns:
        A dictionary containing means, standard deviations, standard errors,
        extracted Tc values, and aggregated LbC metrics.
    """
    model_name = _get_model_name(model_builder)
    meta = dict(scan='coarse', model_name=model_name, L=L, n_runs=n_runs,
                batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                resplit=resplit, debug_mode=debug_mode, base_seed=base_seed)

    completed = _setup_save_dir(save_dir, meta)

    all_temps, all_accs, Tc_list, metrics_list = _load_completed_run_data(save_dir, completed) if completed else (None, [], [], [])

    for run_idx in range(n_runs):
        if run_idx in completed:
            continue

        seed = base_seed + run_idx * 1000
        split_seed = seed if resplit else base_seed

        print(f"\n{'='*50}")
        print(f"Coarse Run {run_idx+1}/{n_runs}  |  seed={seed}  |  split_seed={split_seed}")
        print(f"{'='*50}")

        torch.manual_seed(seed)
        np.random.seed(seed)

        train_loader, val_loader, test_loader = get_loaders_with_seed(
            dataset=full_dataset, batch_size=batch_size,
            debug_mode=debug_mode, seed=split_seed
        )

        temps, accs = confusion_scheme(
            model_builder=model_builder, data_temp=data_temp,
            train_loader=train_loader, val_loader=val_loader,
            test_loader=test_loader, scan='coarse',
            lr=lr, weight_decay=weight_decay, batch_size=batch_size,
            save_results=False,
        )

        if all_temps is None:
            all_temps = temps
        if len(accs) != len(all_temps):
            print(f"  WARN: Incompatible grid length at run {run_idx+1}, skipping.")
            continue

        all_accs.append(np.array(accs))
        m = coarse_scan_quality(temps, accs)
        Tc_list.append(m['Tc_estimate'])
        metrics_list.append(m)

        if save_dir is not None:
            _save_run_txt(save_dir, run_idx, temps, accs, m,
                          {'seed': seed, 'split_seed': split_seed})

        print(f"  Estimated Tc: {m['Tc_estimate']}  |  score: {m['score']:.4f}  |  n_peaks: {m['n_peaks']}")

        del train_loader, val_loader, test_loader
        gc.collect()

    accs_matrix = np.array(all_accs)
    n_valid = accs_matrix.shape[0]
    accs_mean = accs_matrix.mean(axis=0)
    accs_std = accs_matrix.std(axis=0, ddof=1) if n_valid > 1 else np.zeros_like(accs_mean)
    accs_sem = accs_std / np.sqrt(n_valid) if n_valid > 0 else np.zeros_like(accs_mean)

    Tc_arr = np.array([t for t in Tc_list if t is not None], dtype=float)
    Tc_mean = float(Tc_arr.mean())
    Tc_std = float(Tc_arr.std(ddof=1))
    Tc_sem = Tc_std / np.sqrt(len(Tc_arr))

    metric_keys = ['score', 'isolation', 'n_peaks', 'dynamic_range']
    metrics_stats = {}
    for key in metric_keys:
        vals = np.array([m.get(key) for m in metrics_list
                         if isinstance(m.get(key), (int, float, np.floating))], dtype=float)
        if len(vals) > 0:
            metrics_stats[key] = {
                'mean': float(vals.mean()),
                'std': float(vals.std(ddof=1)),
                'sem': float(vals.std(ddof=1) / np.sqrt(len(vals))),
                'values': vals
            }

    return {
        'confusion_temps': all_temps, 'accs_matrix': accs_matrix,
        'accs_mean': accs_mean, 'accs_std': accs_std, 'accs_sem': accs_sem,
        'Tc_mean': Tc_mean, 'Tc_std': Tc_std, 'Tc_sem': Tc_sem,
        'Tc_values': Tc_arr, 'metrics_stats': metrics_stats,
        'n_valid_runs': n_valid, 'resplit': resplit
    }


def fine_scan_stats(
    model_builder: Callable[[], nn.Module],
    full_dataset: Dataset,
    L: int,
    data_temp: list[float] | np.ndarray,
    coarse_results: dict[str, Any],
    fine_window: float = 0.3,
    batch_size: int = 128,
    lr: float = 3e-4,
    weight_decay: float = 1e-6,
    resplit: bool = True,
    debug_mode: bool = False,
    base_seed: int = 42,
    save_dir: str | os.PathLike | None = None,
) -> dict[str, Any]:
    """Execute multiple iterations of the fine scan around coarse estimates.

    Args:
        model_builder: Callable generating a PyTorch model.
        full_dataset: Pre-loaded IsingDataset instance.
        L: Linear size of the lattice.
        data_temp: Array of true physical temperatures.
        coarse_results: Dictionary output from a previous `coarse_scan_stats` run.
        fine_window: Temperature boundary to scan around each coarse estimate.
        batch_size: Batch size for training.
        lr: Learning rate.
        weight_decay: Optimizer weight decay.
        resplit: Whether to re-shuffle the dataset split for every run.
        debug_mode: If True, uses a small subset of data.
        base_seed: Starting random seed.
        save_dir: Folder to save checkpoints, allowing resume capabilities.

    Returns:
        A dictionary containing interpolated accuracies, precise Tc estimates,
        and Fisher-based metrics.
    """
    model_name = _get_model_name(model_builder)
    Tc_coarse = coarse_results['Tc_values']
    n_runs = len(Tc_coarse)

    meta = dict(scan='fine', model_name=model_name, L=L, n_runs=n_runs,
                batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                resplit=resplit, debug_mode=debug_mode, base_seed=base_seed,
                fine_window=fine_window, coarse_Tc_values=Tc_coarse.tolist())

    completed = _setup_save_dir(save_dir, meta)

    _, accs_list_loaded, Tc_list, metrics_list = \
        _load_completed_run_data(save_dir, completed) if completed else (None, [], [], [])

    temps_list = []
    accs_list = []
    if completed:
        for run_idx in sorted(completed):
            t, a, _, _ = _load_run_txt(os.path.join(save_dir, f'run_{run_idx:03d}.txt'))
            temps_list.append(np.array(t))
            accs_list.append(np.array(a))

    for run_idx in range(n_runs):
        if run_idx in completed:
            continue

        seed = base_seed + run_idx * 1000
        split_seed = seed if resplit else base_seed
        guess_Tc_i = float(Tc_coarse[run_idx])

        print(f"\n{'='*50}")
        print(f"Fine Run {run_idx+1}/{n_runs}  |  center={guess_Tc_i:.4f}  |  seed={seed}")
        print(f"{'='*50}")

        torch.manual_seed(seed)
        np.random.seed(seed)

        train_loader, val_loader, test_loader = get_loaders_with_seed(
            dataset=full_dataset, batch_size=batch_size,
            debug_mode=debug_mode, seed=split_seed
        )

        temps, accs = confusion_scheme(
            model_builder=model_builder, data_temp=data_temp,
            train_loader=train_loader, val_loader=val_loader,
            test_loader=test_loader, scan='fine',
            guess_Tc=guess_Tc_i, fine_window=fine_window,
            lr=lr, weight_decay=weight_decay, batch_size=batch_size,
            save_results=False,
        )

        temps_list.append(np.array(temps))
        accs_list.append(np.array(accs))

        m = fisher_fine_scan_v2(temps, accs)
        Tc_list.append(m.get('Tc_estimate'))
        metrics_list.append(m)

        if save_dir is not None:
            _save_run_txt(save_dir, run_idx, temps, accs, m,
                          {'seed': seed, 'split_seed': split_seed, 'coarse_Tc': guess_Tc_i})

        print(f"  Estimated Tc: {m.get('Tc_estimate')}  |  kappa: {m.get('kappa', float('nan')):.2f}")

        del train_loader, val_loader, test_loader
        gc.collect()

    x_lo = max(t[0] for t in temps_list)
    x_hi = min(t[-1] for t in temps_list)
    n_grid = min(len(t) for t in temps_list)
    x_common = np.linspace(x_lo, x_hi, n_grid)

    accs_interp = np.array([np.interp(x_common, t, a) for t, a in zip(temps_list, accs_list)])
    n_valid = accs_interp.shape[0]
    accs_mean = accs_interp.mean(axis=0)
    accs_std = accs_interp.std(axis=0, ddof=1)
    accs_sem = accs_std / np.sqrt(n_valid)

    Tc_arr = np.array([t for t in Tc_list if t is not None], dtype=float)
    Tc_mean = float(Tc_arr.mean())
    Tc_std = float(Tc_arr.std(ddof=1))
    Tc_sem = Tc_std / np.sqrt(len(Tc_arr))

    metric_keys = ['score', 'kappa', 'kappa_norm', 'sigma_Tc']
    metrics_stats = {}
    for key in metric_keys:
        vals = np.array([m.get(key) for m in metrics_list
                         if isinstance(m.get(key), (int, float, np.floating))], dtype=float)
        if len(vals) > 0:
            metrics_stats[key] = {
                'mean': float(vals.mean()),
                'std': float(vals.std(ddof=1)),
                'sem': float(vals.std(ddof=1) / np.sqrt(len(vals))),
                'values': vals
            }

    return {
        'x_common': x_common, 'accs_interp': accs_interp,
        'accs_mean': accs_mean, 'accs_std': accs_std, 'accs_sem': accs_sem,
        'temps_list': temps_list, 'accs_list': accs_list,
        'Tc_mean': Tc_mean, 'Tc_std': Tc_std, 'Tc_sem': Tc_sem,
        'Tc_values': Tc_arr, 'metrics_stats': metrics_stats,
        'n_valid_runs': n_valid
    }


# =============================================================================
# Load and utility routines (I/O)
# =============================================================================
def load_confusion_results(filepath: str | os.PathLike) -> dict[str, Any]:
    """Read a file produced by `_save_confusion_results`.

    Args:
        filepath: Path to the results text file.

    Returns:
        A dictionary containing the parsed 'metadata' (as a dictionary), 
        and two numpy arrays 'temps' and 'accuracies' containing the numerical data.
    """
    metadata = {}
    temps, accs = [], []

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()

            # Empty lines or separators
            if not line or line == '#' or line.startswith('# =') or line.startswith('# -'):
                continue

            # Metadata lines: "# key: value"
            if line.startswith('#'):
                content = line[1:].strip()
                if ':' in content:
                    key, _, value = content.partition(':')
                    metadata[key.strip()] = value.strip()
                continue

            # Data lines: "temperature accuracy"
            parts = line.split()
            if len(parts) == 2:
                try:
                    temps.append(float(parts[0]))
                    accs.append(float(parts[1]))
                except ValueError:
                    continue  # Skip non-numeric lines (e.g., data header)

    return {
        'metadata': metadata,
        'temps': np.array(temps),
        'accuracies': np.array(accs)
    }

def load_coarse_Tc_values(save_dir: str | os.PathLike) -> dict[str, Any]:
    """Read Tc estimates from a completed and saved coarse scan on disk.

    Useful to initialize a fine scan without recalculating the coarse metrics.

    Args:
        save_dir: Path to the directory where coarse run files are stored.

    Returns:
        A dictionary containing the 'Tc_values' array.
    """
    if not os.path.isdir(save_dir):
        raise FileNotFoundError(f"Coarse scan folder not found: '{save_dir}'.")

    completed = _find_completed_runs(save_dir)
    if not completed:
        raise RuntimeError(f"No completed runs found in '{save_dir}'.")

    _, _, Tc_list, _ = _load_completed_run_data(save_dir, completed)
    Tc_arr = np.array([t for t in Tc_list if t is not None], dtype=float)

    if len(Tc_arr) == 0:
        raise RuntimeError(f"No valid Tc estimate found in '{save_dir}'.")

    print(f"Loaded {len(Tc_arr)} Tc estimates from the saved coarse scan.")
    return {'Tc_values': Tc_arr}


def load_scan_stats(save_dir: str | os.PathLike) -> dict[str, Any]:
    """Read a saved session from either coarse_scan_stats or fine_scan_stats.

    Args:
        save_dir: Directory containing the metadata and run logs.

    Returns:
        A dictionary formatting the stats identically to the outputs of
        the active `_scan_stats` functions, directly suitable for plotting.
    """
    meta = _load_metadata(save_dir)
    scan = meta.get('scan', 'coarse')
    completed = sorted(_find_completed_runs(save_dir))

    if not completed:
        raise ValueError(f"No runs found in '{save_dir}'.")

    temps_list, accs_list, Tc_list, metrics_list = [], [], [], []
    for run_idx in completed:
        t, a, m, _ = _load_run_txt(os.path.join(save_dir, f'run_{run_idx:03d}.txt'))
        temps_list.append(np.array(t))
        accs_list.append(np.array(a))
        Tc_list.append(m.get('Tc_estimate'))
        metrics_list.append(m)

    n_valid = len(temps_list)
    Tc_arr = np.array([t for t in Tc_list if t is not None], dtype=float)
    Tc_mean = float(Tc_arr.mean())
    Tc_std = float(Tc_arr.std(ddof=1)) if len(Tc_arr) > 1 else 0.0
    Tc_sem = Tc_std / np.sqrt(len(Tc_arr))

    def _mstats(keys):
        out = {}
        for key in keys:
            vals = np.array([m.get(key) for m in metrics_list
                             if isinstance(m.get(key), (int, float, np.floating))], dtype=float)
            if len(vals) > 0:
                out[key] = {
                    'mean': float(vals.mean()),
                    'std': float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    'sem': (float(vals.std(ddof=1)) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0,
                    'values': vals
                }
        return out

    if scan == 'coarse':
        accs_matrix = np.array(accs_list)
        accs_mean = accs_matrix.mean(axis=0)
        accs_std = accs_matrix.std(axis=0, ddof=1) if n_valid > 1 else np.zeros_like(accs_mean)
        accs_sem = accs_std / np.sqrt(n_valid)
        return {
            'confusion_temps': temps_list[0].tolist(),
            'accs_matrix': accs_matrix,
            'accs_mean': accs_mean,
            'accs_std': accs_std,
            'accs_sem': accs_sem,
            'Tc_mean': Tc_mean,
            'Tc_std': Tc_std,
            'Tc_sem': Tc_sem,
            'Tc_values': Tc_arr,
            'metrics_stats': _mstats(['score', 'isolation', 'n_peaks', 'dynamic_range']),
            'n_valid_runs': n_valid,
            'resplit': meta.get('resplit', True),
        }

    elif scan == 'fine':
        x_lo = max(t[0] for t in temps_list)
        x_hi = min(t[-1] for t in temps_list)
        n_grid = min(len(t) for t in temps_list)
        x_common = np.linspace(x_lo, x_hi, n_grid)
        accs_interp = np.array([np.interp(x_common, t, a) for t, a in zip(temps_list, accs_list)])
        accs_mean = accs_interp.mean(axis=0)
        accs_std = accs_interp.std(axis=0, ddof=1) if n_valid > 1 else np.zeros_like(accs_mean)
        accs_sem = accs_std / np.sqrt(n_valid)
        return {
            'x_common': x_common,
            'accs_interp': accs_interp,
            'accs_mean': accs_mean,
            'accs_std': accs_std,
            'accs_sem': accs_sem,
            'temps_list': temps_list,
            'accs_list': accs_list,
            'Tc_mean': Tc_mean,
            'Tc_std': Tc_std,
            'Tc_sem': Tc_sem,
            'Tc_values': Tc_arr,
            'metrics_stats': _mstats(['score', 'kappa', 'kappa_norm', 'sigma_Tc']),
            'n_valid_runs': n_valid,
        }
    else:
        raise ValueError(f"Unknown scan type in metadata: '{scan}'.")


def _get_model_name(model_builder: Callable) -> str:
    """Extract a representative name from the provided model generator."""
    model = model_builder()
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    hidden_layers = layers[:-1]
    dims = 'x'.join(str(l.out_features) for l in hidden_layers)
    base_name = getattr(model_builder, '__name__', None) or \
                getattr(model_builder, 'func', model_builder).__name__
    return f"{base_name}_{dims}"


def _save_metadata(save_dir: str, meta: dict) -> None:
    """Save metadata dictionaries to a JSON file."""
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)


def _load_metadata(save_dir: str) -> dict:
    """Load metadata dictionaries from a JSON file."""
    with open(os.path.join(save_dir, 'metadata.json'), 'r') as f:
        return json.load(f)


def _check_metadata_compat(existing: dict, new: dict) -> None:
    """Raise ValueError if critical parameters do not match."""
    str_keys = ['scan', 'model_name', 'L', 'n_runs', 'batch_size', 'resplit', 'debug_mode', 'base_seed']
    flt_keys = ['lr', 'weight_decay']
    if new.get('scan') == 'fine':
        flt_keys.append('fine_window')

    for k in str_keys:
        if k in new and existing.get(k) != new[k]:
            raise ValueError(f"Parameter '{k}' incompatible with saved session: "
                             f"was {existing.get(k)!r}, now {new[k]!r}.")
    for k in flt_keys:
        if k in new and abs(float(existing.get(k, 0)) - float(new[k])) > 1e-12:
            raise ValueError(f"Float parameter '{k}' incompatible: "
                             f"was {existing.get(k)}, now {new[k]}.")


def _find_completed_runs(save_dir: str) -> set[int]:
    """Return a set of already saved run indices."""
    if not os.path.isdir(save_dir):
        return set()
    done = set()
    for fname in os.listdir(save_dir):
        if fname.startswith('run_') and fname.endswith('.txt'):
            try:
                done.add(int(fname[4:7]))
            except ValueError:
                pass
    return done


def _setup_save_dir(save_dir: str | os.PathLike | None, meta: dict) -> set[int]:
    """Create the directory and metadata if new, or verify compatibility."""
    if save_dir is None:
        return set()
    save_dir = str(save_dir)
    meta_path = os.path.join(save_dir, 'metadata.json')
    if os.path.isfile(meta_path):
        _check_metadata_compat(_load_metadata(save_dir), meta)
        completed = _find_completed_runs(save_dir)
        print(f"Resume: found {len(completed)} completed runs in '{save_dir}'.")
    else:
        _save_metadata(save_dir, meta)
        completed = set()
        print(f"New session saved in '{save_dir}'.")
    return completed


def _save_run_txt(save_dir: str, run_idx: int, temps: list[float], accs: list[float], metrics: dict, extra_meta: dict) -> None:
    """Save a single run data log with a self-descriptive header."""
    filepath = os.path.join(save_dir, f'run_{run_idx:03d}.txt')
    with open(filepath, 'w') as f:
        f.write(f"# timestamp:          {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"# run_idx:            {run_idx}\n")
        for k, v in extra_meta.items():
            f.write(f"# {k:<20} {v}\n")
        f.write("# --- Metrics ---\n")
        for k, v in metrics.items():
            if v is not None:
                f.write(f"# metric_{k:<16} {v}\n")
        f.write("# --- Data ---\n")
        f.write("# guess_Tc    accuracy\n")
        for t, a in zip(temps, accs):
            f.write(f"  {t:.4f}      {float(a):.6f}\n")


def _load_run_txt(filepath: str) -> tuple[list[float], list[float], dict, dict]:
    """Read a run file retrieving arrays and embedded metadata."""
    temps, accs, extra_meta, metrics = [], [], {}, {}

    def _cast(v):
        try: return int(v)
        except ValueError: pass
        try: return float(v)
        except ValueError: return v

    with open(filepath, 'r') as f:
        for line in f:
            s = line.strip()
            
            if s.startswith('#'):
                content = s[1:].strip()
                
                # ITA/ENG for retrocompatibility
                if content in ('--- Metrics ---', '--- Metriche ---', '--- Data ---', '--- Dati ---', 'guess_Tc    accuracy'):
                    continue
                
                if ':' in content:
                    k, v = content.split(':', 1)
                else:
                    parts = content.split(maxsplit=1)
                    if len(parts) == 2:
                        k, v = parts
                    else:
                        continue  
                        
                k, v = k.strip(), v.strip()

                if k.startswith('metric_'):
                    metrics[k[len('metric_'):]] = _cast(v)
                elif k != 'timestamp':
                    extra_meta[k] = _cast(v)
            
            elif s:
                parts = s.split()
                if len(parts) == 2:
                    try:
                        temps.append(float(parts[0]))
                        accs.append(float(parts[1]))
                    except ValueError:
                        pass

    return temps, accs, metrics, extra_meta

def _load_completed_run_data(save_dir: str, completed: set[int]) -> tuple[list[float], list[np.ndarray], list[float], list[dict]]:
    """Load all completed runs arrays from the designated save directory."""
    all_temps, accs_list, Tc_list, metrics_list = None, [], [], []
    for run_idx in sorted(completed):
        temps, accs, metrics, _ = _load_run_txt(os.path.join(save_dir, f'run_{run_idx:03d}.txt'))
        if all_temps is None:
            all_temps = temps
        accs_list.append(np.array(accs))
        Tc_list.append(metrics.get('Tc_estimate'))
        metrics_list.append(metrics)
    return all_temps, accs_list, Tc_list, metrics_list


def _save_confusion_results(
    filepath: str, confusion_temps: list[float], accuracies: list[float], scan: str,
    guess_Tc: float | None, fine_window: float, model_name: str, lr: float, weight_decay: float,
    batch_size: int, train_loader: DataLoader, val_loader: DataLoader, test_loader: DataLoader,
    data_temp: list[float] | np.ndarray
) -> None:
    """Save the standard confusion scheme results in a standalone TXT file."""
    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    n_test = len(test_loader.dataset)
    n_total = n_train + n_val + n_test
    n_temps = len(data_temp)
    T_min = min(data_temp)
    T_max = max(data_temp)
    n_per_T = n_total // n_temps

    first_batch = next(iter(train_loader))
    grid_shape = tuple(first_batch[0].shape[1:])
    L = grid_shape[-1]

    with open(filepath, 'w') as f:
        f.write("# ============================================================\n")
        f.write("# Confusion Scheme — Results\n")
        f.write(f"# Date and time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("# ============================================================\n#\n")
        f.write("# --- Model Parameters ---\n")
        f.write(f"# model:              {model_name}\n")
        f.write(f"# optimizer:          Adam\n")
        f.write(f"# learning_rate:      {lr}\n")
        f.write(f"# weight_decay:       {weight_decay}\n")
        f.write(f"# batch_size:         {batch_size}\n")
        f.write(f"# loss:               BCEWithLogitsLoss\n")
        f.write(f"# early_stopping:     patience=15\n#\n")
        f.write("# --- Dataset Parameters ---\n")
        f.write(f"# L:                  {L}\n")
        f.write(f"# T_min:              {T_min}\n")
        f.write(f"# T_max:              {T_max}\n")
        f.write(f"# n_temperatures:     {n_temps}\n")
        f.write(f"# samples_per_T:      {n_per_T}\n")
        f.write(f"# total_samples:      {n_total}\n")
        f.write(f"# train_samples:      {n_train}\n")
        f.write(f"# val_samples:        {n_val}\n")
        f.write(f"# test_samples:       {n_test}\n#\n")
        f.write("# --- Confusion Scheme Parameters ---\n")
        f.write(f"# scan:               {scan}\n")
        if scan == 'fine':
            f.write(f"# guess_Tc:           {guess_Tc}\n")
            f.write(f"# fine_window:        {fine_window}\n")
        f.write(f"# n_confusion_points: {len(confusion_temps)}\n#\n")
        f.write("# --- Data ---\n")
        f.write("# guess_Tc    accuracy(%)\n")
        for t, a in zip(confusion_temps, accuracies):
            f.write(f"  {t:.4f}      {float(a):.4f}\n")