"""Pre-validation tests for neural network models.

This module provides diagnostic tools to test and tune the neural
network architectures before running the full Learning by Confusion
scheme.

It includes:
- `lr_range_test`: A learning rate range test to find the optimal
  initial learning rate.
- `overfitting_test`: A standard training loop with early stopping
  to check if the model has enough capacity to overfit or learn
  the dataset properly at a fixed assumed critical temperature.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn, optim
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Import necessary utilities from the confusion training module
from .confusion_training import assign_label, accuracy, EarlyStopping

__all__ = ["lr_range_test", "overfitting_test"]


def lr_range_test(
    model_builder: Callable[[], nn.Module],
    train_loader: DataLoader,
    guess_Tc: float,
    start_lr: float = 1e-6,
    end_lr: float = 1e-1,
    num_steps: int = 200
) -> None:
    """Perform a Learning Rate Range Test.

    Gradually increases the learning rate from `start_lr` to `end_lr` over
    a specified number of steps, plotting the loss at each step. This plot
    helps identify the optimal maximum learning rate (usually an order of 
    magnitude beafore the rise of the loss).

    Args:
        model_builder: A callable returning a new, uninitialized PyTorch model.
        train_loader: DataLoader providing the training batches.
        guess_Tc: The assumed critical temperature threshold to generate labels.
        start_lr: The initial, very small learning rate.
        end_lr: The final, large learning rate.
        num_steps: The total number of iterations to perform.
    """
    model = model_builder()
    optimizer = optim.Adam(model.parameters(), lr=start_lr)

    # Exponentially increase the learning rate
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: (end_lr / start_lr) ** (step / num_steps)
    )

    loss_fn = nn.BCEWithLogitsLoss()

    lrs = []
    losses = []
    step = 0

    for grids, temps, _ in train_loader:
        if step >= num_steps:
            break
            
        model.train()
        
        # Forward pass
        z_pred = model(grids)
        
        # Generate target labels using the true batch temperatures
        y_true = assign_label(temps, guess_Tc)

        # Compute loss
        loss = loss_fn(z_pred, y_true)

        # Backward pass & optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        # Record metrics
        lrs.append(optimizer.param_groups[0]['lr'])
        losses.append(loss.item())
        step += 1

    # Plot the results
    plt.figure(figsize=(8, 5))
    plt.plot(lrs, losses, color='blue', linewidth=2)
    plt.xscale('log')
    plt.xlabel("Learning Rate (log scale)")
    plt.ylabel("Loss")
    plt.title(f"Learning Rate Range Test (Assumed Tc = {guess_Tc:.3f})")
    plt.grid(True, alpha=0.4, which="both", ls="--")
    plt.tight_layout()
    plt.show()


def overfitting_test(
    model_builder: Callable[[], nn.Module],
    train_loader: DataLoader,
    val_loader: DataLoader,
    guess_Tc: float
) -> tuple[list[float], list[float]]:
    """Run a standard training loop to verify the model's capacity.

    This function trains the model on a fixed label assumption (`guess_Tc`)
    to check if the network can properly minimize the loss and achieve
    high accuracy. It utilizes early stopping to prevent unnecessary epochs.

    Args:
        model_builder: A callable returning a new, uninitialized PyTorch model.
        train_loader: DataLoader providing the training batches.
        val_loader: DataLoader providing the validation batches.
        guess_Tc: The assumed critical temperature threshold to generate labels.

    Returns:
        A tuple `(train_accuracies, val_accuracies)` containing the lists 
        of accuracies achieved at the end of each completed epoch.
    """
    EPOCHS = 100

    # Ensure the .checkpoints folder exists before triggering EarlyStopping
    import os
    os.makedirs('./.checkpoints', exist_ok=True)

    early_stopping = EarlyStopping(
        patience=15,
        verbose=True,
        path='./.checkpoints/model_checkpoint.pt'
    )

    train_losses, train_accuracies = [], []
    val_losses, val_accuracies = [], []

    loss_function = nn.BCEWithLogitsLoss()
    model = model_builder()
    optimizer = optim.Adam(model.parameters(), lr=3e-4)

    for epoch in range(EPOCHS):
        # ---------------------------------------------------------
        # TRAINING PHASE
        # ---------------------------------------------------------
        model.train()

        train_loss = 0.0
        train_acc = 0.0

        for grid_train, temp_train, _ in train_loader:
            z_pred = model(grid_train)
            y_true = assign_label(temp_train, guess_Tc)

            loss = loss_function(z_pred, y_true)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            with torch.no_grad():
                train_acc += accuracy(z_pred, y_true)

        train_losses.append(train_loss / len(train_loader))
        train_acc = train_acc / len(train_loader)
        train_accuracies.append(train_acc)

        # ---------------------------------------------------------
        # VALIDATION PHASE
        # ---------------------------------------------------------
        model.eval()
        validation_loss = 0.0
        val_acc = 0.0

        with torch.no_grad():
            for grid_val, temp_val, _ in val_loader:
                z_pred = model(grid_val)
                y_true = assign_label(temp_val, guess_Tc)

                loss = loss_function(z_pred, y_true)
                validation_loss += loss.item()
                val_acc += accuracy(z_pred, y_true)

            avg_val_loss = validation_loss / len(val_loader)
            early_stopping(avg_val_loss, model)

            val_acc = val_acc / len(val_loader)
            val_accuracies.append(val_acc)
            val_losses.append(validation_loss)

            print(f"Epoch: {epoch:03d} | Train Acc: {float(train_acc):.2f}% | Val Acc: {float(val_acc):.2f}%")

            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break

    return train_accuracies, val_accuracies