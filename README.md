# Learning by confusion: Phase transition discovery via Neural Networks

![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

This project implements the "Learning-by-confusion" (LbC) method, introduced by van Nieuwenburg et al. (2017), to determine the critical temperature of the 2D Ising model using artificial neural networks, without any prior knowledge of the physical labels (phases). 
Furthermore, specific metrics have been developed within the project to quantify and compare the performance of different neural network architectures.

## The Project and Physical Background
LbC is defined as an unsupervised method that leverages supervised techniques. The goal is to determine the critical value of a certain parameter (e.g., temperature) that identifies a phase transition in a given thermodynamic system. This is particularly useful for quantum many-body physics problems, where the Hilbert space grows exponentially, making standard numerical methods inefficient.

The method consists of several training and testing iterations of a neural network, where data labeling is assigned dynamically. For each training cycle, a critical temperature $T'_c$ is assumed. If a sample was generated at a temperature $T$:

* $T \le T'_c \implies$ the state is labeled as ordered
* $T > T'_c \implies$ the state is labeled as disordered

The method is based on the principle that the neural network achieves its best performance (highest accuracy on the test set) only when the assumption matches the true value, i.e., $T'_c = T_c$. In this case, the structure learned during training corresponds to the true physics of the system. This mechanism generates the characteristic "W" shape of the accuracy curve as a function of $T'_c$, where the central peak reveals the critical temperature.

**2D Ising Model**

The Ising model is the classic *toy model* for studying phase transitions, chosen for its generality and simplicity. The Hamiltonian of the system is given by:

$$
H = -J \sum_{\langle ij \rangle} s_i s_j
$$

The dataset used for training was generated from scratch via Monte Carlo sampling of spin lattices, evolved to thermal equilibrium using the Wolff *cluster* algorithm.

## Main Results
Several models were compared (shallow networks with varying numbers of neurons in the hidden layer). A coarse temperature scan was performed first, followed by a fine scan with a narrower range centered around the maximum identified in the first phase.

![plot accuracy](plots_and_metrics/single_run/Shallow_model_16/image.png)

To mathematically evaluate the network's adequacy in finding the transition, two custom metrics are proposed:

**1. Coarse Scan Quality:**
Evaluates the isolation of the central peak from background noise and penalizes the presence of ambiguous multiple peaks.
$$
\text{Coarse Scan Quality} = \frac{\text{Central peak prominence/Noise scale}}{\text{Number of significant peaks}}
$$

**2. "Fisher" Curvature:**
Evaluates the precision and sharpness of the peak during the fine scan by calculating the second derivative of the locally fitted parabola.
$$
\kappa = -\frac{d^2 \text{Accuracy}}{d(T'_c) ^2}\Bigg|_{T'_c=T_c}
$$

## Repository Structure

```text
lbc-evaluation/
│
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
│
├── src/
│   └── lbconfusion_evaluation/        # Main code package
│       ├── __init__.py
│       ├── MC_simulation_and_analysis.py  # Monte Carlo and dataset generation
│       ├── model_pre_validation.py        # Pre-validation tests (e.g., LR Range test)
│       ├── confusion_training.py          # Learning by Confusion core
│       ├── metrics.py                     # Quality metrics calculation
│       └── plot_and_print.py              # Plots and terminal output
│
├── examples/                          # Demonstration notebooks
│   ├── 00-generate_and_analyse_dataset.ipynb
│   ├── 01-prevalidation.ipynb
│   ├── 02-confusion_training.ipynb
│   └── 03-plot_and_result.ipynb
│
├── dataset/                           # Directory for generated .npz datasets
├── sessions/                          # Metadata and logs of repeated sessions
├── results/                           # Raw results of single runs
└── plots_and_metrics/                 # Saved tables and plots
```

## Installation and Usage
```bash
# 1. Clone the repository
git clone [https://github.com/ascudino/lbc-evaluation.git](https://github.com/ascudino/learning-by-confusion.git)
cd lbc-evaluation

# 2. Create and activate a virtual environment (optional but recommended)
python -m venv venv
# On Linux/Mac:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# 3. Install required dependencies
pip install -r requirements.txt
```

### Examples
To understand the project's workflow, Jupyter notebooks are provided in the examples/ folder:
1) **00-generate_and_analyse_dataset.ipynb**: Generates spin configurations via Monte Carlo and estimates the theoretical-statistical $T_c$.
2) **01-prevalidation.ipynb**: Performs integrity tests (such as the Learning Rate Range Test) on the chosen PyTorch architecture.
3) **02-confusion_training.ipynb**: Runs the training and produces the accuracy curves, extracting the $T_c$
4) **03-plot_and_result.ipynb**: Loads the saved results to generate plots and calculate the isolation and curvature metrics.

## References
van Nieuwenburg, E., Liu, YH. & Huber, S. Learning phase transitions by confusion. Nature Phys 13, 435–439 (2017).