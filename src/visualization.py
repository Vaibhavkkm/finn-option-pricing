# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Visualization Module

Publication-quality plotting functions for all project figures.
Includes surface plots, heatmaps, convergence plots, and comparisons.
"""

from typing import Dict, List, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

# nice defaults for publication figures
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.figsize': (8, 6),
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# color palette
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'accent': '#F18F01',
    'success': '#2A9D8F',
    'error': '#E63946',
    'neutral': '#6B7280'
}


def plot_option_surface(S_grid: np.ndarray, t_grid: np.ndarray, V_grid: np.ndarray,
                        title: str = "European Call Option Price Surface",
                        xlabel: str = "Stock Price S", ylabel: str = "Time t",
                        zlabel: str = "Option Price V", cmap: str = "viridis",
                        save_path: Optional[str] = None, figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
    """
    3D surface plot of option prices over (S, t) domain.
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    surf = ax.plot_surface(
        S_grid, t_grid, V_grid,
        cmap=cmap, edgecolor='none', alpha=0.9, antialiased=True
    )
    
    ax.set_xlabel(xlabel, labelpad=10)
    ax.set_ylabel(ylabel, labelpad=10)
    ax.set_zlabel(zlabel, labelpad=10)
    ax.set_title(title, pad=20)
    
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.1)
    ax.view_init(elev=25, azim=45)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_error_heatmap(S_grid: np.ndarray, t_grid: np.ndarray, error_grid: np.ndarray,
                       title: str = "Absolute Error Heatmap", xlabel: str = "Time t",
                       ylabel: str = "Stock Price S", cmap: str = "Reds",
                       log_scale: bool = False, save_path: Optional[str] = None,
                       figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
    """
    Heatmap showing error distribution across the domain.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if log_scale:
        norm = mcolors.LogNorm(vmin=error_grid[error_grid > 0].min(), 
                               vmax=error_grid.max())
    else:
        norm = None
    
    im = ax.pcolormesh(t_grid, S_grid, error_grid, cmap=cmap, norm=norm, shading='auto')
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('Error' + (' (log scale)' if log_scale else ''))
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_training_loss(history: Dict, title: str = "FINN Training Loss",
                       log_scale: bool = True, save_path: Optional[str] = None,
                       figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
    """
    Plot training loss curves showing total, PDE, IC, and BC losses.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    epochs = history['epoch']
    
    ax.plot(epochs, history['loss_total'], 
            label='Total Loss', color=COLORS['primary'], linewidth=2)
    
    if 'loss_pde' in history:
        ax.plot(epochs, history['loss_pde'], 
                label='PDE Loss', color=COLORS['secondary'], linewidth=1.5, alpha=0.8)
    if 'loss_ic' in history:
        ax.plot(epochs, history['loss_ic'], 
                label='IC Loss', color=COLORS['accent'], linewidth=1.5, alpha=0.8)
    if 'loss_bc' in history:
        ax.plot(epochs, history['loss_bc'], 
                label='BC Loss', color=COLORS['success'], linewidth=1.5, alpha=0.8)
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(title)
    ax.legend(loc='upper right')
    
    if log_scale:
        ax.set_yscale('log')
    
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_convergence_collocation(n_points: List[int], errors: List[float],
                                  error_std: Optional[List[float]] = None,
                                  title: str = "Convergence: Collocation Point Refinement",
                                  save_path: Optional[str] = None, show_fit: bool = True,
                                  figsize: Tuple[int, int] = (8, 6)) -> plt.Figure:
    """
    Log-log convergence plot showing error vs number of collocation points.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    n_points = np.array(n_points)
    errors = np.array(errors)
    
    if error_std is not None:
        ax.errorbar(n_points, errors, yerr=error_std, 
                   fmt='o-', color=COLORS['primary'], capsize=5,
                   markersize=8, linewidth=2, label='L2 Relative Error')
    else:
        ax.plot(n_points, errors, 'o-', color=COLORS['primary'],
               markersize=8, linewidth=2, label='L2 Relative Error')
    
    # fit line
    if show_fit and len(n_points) > 2:
        log_n = np.log(n_points)
        log_err = np.log(errors)
        slope, intercept = np.polyfit(log_n, log_err, 1)
        
        fit_n = np.logspace(np.log10(n_points.min()), np.log10(n_points.max()), 50)
        fit_err = np.exp(intercept) * fit_n**slope
        
        ax.plot(fit_n, fit_err, '--', color=COLORS['neutral'], linewidth=1.5,
               label=f'Fit: slope = {slope:.2f}')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Number of Collocation Points')
    ax.set_ylabel('L2 Relative Error')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_convergence_architecture(results: Dict, metric: str = 'L2_error',
                                   title: str = "Accuracy vs Network Architecture",
                                   save_path: Optional[str] = None,
                                   figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
    """
    Plot accuracy vs number of parameters for different architectures.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    n_params = np.array(results['n_parameters'])
    errors = np.array(results[metric])
    layers = np.array(results['hidden_layers'])
    neurons = np.array(results['neurons'])
    
    scatter = ax.scatter(n_params, errors, c=layers, cmap='viridis',
                        s=100, alpha=0.8, edgecolors='white')
    
    # annotations
    for _i, (n, e, l, neu) in enumerate(zip(n_params, errors, layers, neurons)):
        ax.annotate(f'{l}×{neu}', (n, e), textcoords='offset points',
                   xytext=(5, 5), fontsize=8)
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Number of Parameters')
    ax.set_ylabel('L2 Relative Error')
    ax.set_title(title)
    
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label('Hidden Layers')
    
    ax.grid(True, which='both', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_method_comparison(methods: List[str], L2_errors: List[float],
                           Linf_errors: List[float], runtimes: List[float],
                           title: str = "Method Comparison",
                           save_path: Optional[str] = None,
                           figsize: Tuple[int, int] = (12, 5)) -> plt.Figure:
    """
    Bar chart comparing L2 error, max error, and runtime across methods.
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    x = np.arange(len(methods))
    width = 0.6
    
    # L2 Error
    axes[0].bar(x, L2_errors, width, color=COLORS['primary'])
    axes[0].set_ylabel('L2 Relative Error')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods)
    axes[0].set_title('L2 Error')
    axes[0].set_yscale('log')
    
    # Max Error
    axes[1].bar(x, Linf_errors, width, color=COLORS['secondary'])
    axes[1].set_ylabel('L∞ Error')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods)
    axes[1].set_title('Maximum Error')
    axes[1].set_yscale('log')
    
    # Runtime
    axes[2].bar(x, runtimes, width, color=COLORS['accent'])
    axes[2].set_ylabel('Runtime (seconds)')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(methods)
    axes[2].set_title('Computation Time')
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_collocation_points(S: np.ndarray, t: np.ndarray,
                            S_range: Tuple[float, float] = (0, 200),
                            t_range: Tuple[float, float] = (0, 1),
                            title: str = "Collocation Point Distribution",
                            save_path: Optional[str] = None,
                            figsize: Tuple[int, int] = (8, 6)) -> plt.Figure:
    """
    Scatter plot showing collocation point distribution.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.scatter(t.flatten(), S.flatten(), alpha=0.5, s=10, 
               color=COLORS['primary'], edgecolors='none')
    
    ax.set_xlim(t_range)
    ax.set_ylim(S_range)
    ax.set_xlabel('Time t')
    ax.set_ylabel('Stock Price S')
    ax.set_title(title)
    
    ax.axhline(y=100, color=COLORS['accent'], linestyle='--', 
               linewidth=1.5, label='Strike K=100')
    ax.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_solution_comparison(S: np.ndarray, V_analytical: np.ndarray, V_pinn: np.ndarray,
                             V_fd: Optional[np.ndarray] = None, t_fixed: float = 0.0,
                             title: str = "Option Price Comparison at t=0",
                             save_path: Optional[str] = None,
                             figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
    """
    Compare solutions from different methods at fixed time, plus error subplot.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, height_ratios=[2, 1])
    
    ax1.plot(S, V_analytical, '-', color=COLORS['primary'], linewidth=2,
            label='Analytical (Black-Scholes)')
    ax1.plot(S, V_pinn, '--', color=COLORS['secondary'], linewidth=2,
            label='FINN')
    if V_fd is not None:
        ax1.plot(S, V_fd, ':', color=COLORS['accent'], linewidth=2,
                label='Finite Difference')
    
    ax1.set_ylabel('Option Price V')
    ax1.set_title(title)
    ax1.legend()
    ax1.set_xlim([S.min(), S.max()])
    
    # error subplot
    error_pinn = np.abs(V_pinn - V_analytical)
    ax2.semilogy(S, error_pinn, '-', color=COLORS['secondary'], 
                linewidth=1.5, label='FINN Error')
    if V_fd is not None:
        error_fd = np.abs(V_fd - V_analytical)
        ax2.semilogy(S, error_fd, '-', color=COLORS['accent'],
                    linewidth=1.5, label='FD Error')
    
    ax2.set_xlabel('Stock Price S')
    ax2.set_ylabel('Absolute Error')
    ax2.legend()
    ax2.set_xlim([S.min(), S.max()])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_network_architecture(hidden_layers: int = 4, neurons_per_layer: int = 50,
                              title: str = "FINN Architecture",
                              save_path: Optional[str] = None,
                              figsize: Tuple[int, int] = (12, 6)) -> plt.Figure:
    """
    Diagram showing neural network structure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    layers = [2] + [neurons_per_layer] * hidden_layers + [1]
    n_layers = len(layers)
    
    layer_x = np.linspace(0, 10, n_layers)
    max_neurons = min(neurons_per_layer, 8)
    
    for i, (x, n) in enumerate(zip(layer_x, layers)):
        n_draw = min(n, max_neurons)
        y_positions = np.linspace(-1, 1, n_draw)
        
        for y in y_positions:
            circle = plt.Circle((x, y), 0.08, color=COLORS['primary'], 
                               fill=True, alpha=0.8)
            ax.add_patch(circle)
        
        if n > max_neurons:
            ax.text(x, 0, '...', ha='center', va='center', fontsize=12)
        
        # connections to next layer
        if i < n_layers - 1:
            next_n = min(layers[i + 1], max_neurons)
            next_y = np.linspace(-1, 1, next_n)
            for y1 in y_positions:
                for y2 in next_y:
                    ax.plot([x, layer_x[i + 1]], [y1, y2], 
                           color='gray', alpha=0.1, linewidth=0.5)
        
        label = f'({n})' if n > max_neurons else str(n)
        ax.text(x, -1.5, label, ha='center', fontsize=10)
    
    ax.text(layer_x[0], 1.5, 'Input\n(S, t)', ha='center', fontsize=10)
    ax.text(layer_x[-1], 1.5, 'Output\n(V)', ha='center', fontsize=10)
    for i in range(1, n_layers - 1):
        ax.text(layer_x[i], 1.5, f'Hidden {i}', ha='center', fontsize=9)
    
    ax.set_xlim(-1, 11)
    ax.set_ylim(-2, 2)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=14, pad=20)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_sampling_comparison(samples_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
                             title: str = "Sampling Strategy Comparison",
                             save_path: Optional[str] = None,
                             figsize: Tuple[int, int] = (15, 5)) -> plt.Figure:
    """
    Compare different collocation sampling strategies side by side.
    """
    n_methods = len(samples_dict)
    fig, axes = plt.subplots(1, n_methods, figsize=figsize)
    
    if n_methods == 1:
        axes = [axes]
    
    colors = [COLORS['primary'], COLORS['secondary'], COLORS['accent']]
    
    for ax, (method, (S, t)), color in zip(axes, samples_dict.items(), colors):
        ax.scatter(t.flatten(), S.flatten(), alpha=0.4, s=5, 
                  color=color, edgecolors='none')
        ax.axhline(y=100, color='black', linestyle='--', alpha=0.5, linewidth=1)
        ax.set_xlabel('Time t')
        ax.set_ylabel('Stock Price S')
        ax.set_title(method)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 200])
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


if __name__ == "__main__":
    print("Testing visualization functions...")
    
    # test surface
    S = np.linspace(0, 200, 100)
    t = np.linspace(0, 1, 50)
    S_grid, t_grid = np.meshgrid(S, t, indexing='ij')
    V_grid = np.maximum(S_grid - 100, 0) * np.exp(-0.05 * (1 - t_grid))
    
    fig = plot_option_surface(S_grid, t_grid, V_grid)
    plt.close()
    print("  ✓ Surface plot")
    
    # test training loss
    history = {
        'epoch': list(range(0, 1000, 100)),
        'loss_total': [1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001],
        'loss_pde': [0.8, 0.4, 0.15, 0.08, 0.04, 0.015, 0.008, 0.004, 0.0015, 0.0008],
        'loss_ic': [0.15, 0.08, 0.04, 0.015, 0.008, 0.004, 0.0015, 0.0008, 0.0004, 0.00015],
        'loss_bc': [0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001, 0.00005]
    }
    fig = plot_training_loss(history)
    plt.close()
    print("  ✓ Training loss plot")
    
    # test convergence
    n_points = [500, 1000, 2000, 5000, 10000]
    errors = [0.05, 0.025, 0.012, 0.005, 0.002]
    fig = plot_convergence_collocation(n_points, errors)
    plt.close()
    print("  ✓ Convergence plot")
    
    print("\nAll visualization tests passed!")
