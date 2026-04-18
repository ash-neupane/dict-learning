from matplotlib import pyplot as plt

def visualize(self, figure_size=(15, 10)) -> None:
    """
    Comprehensive visualization of the dataset.
    Shows:
    1. Sparsity pattern of W
    2. Concept correlation heatmap (C^T C)
    3. Concept usage histogram
    4. Sample activation patterns
    """
    fig = plt.figure(figsize=figure_size)
    gs = fig.add_gridspec(2, 3)
    
    # 1. Sparsity pattern
    ax1 = fig.add_subplot(gs[0, 0])
    self._plot_sparsity_pattern(ax1)
    
    # 2. Concept correlations
    ax2 = fig.add_subplot(gs[0, 1])
    self._plot_concept_correlations(ax2)
    
    # 3. Concept usage
    ax3 = fig.add_subplot(gs[0, 2])
    self._plot_concept_usage(ax3)
    
    # 4. Sample activations
    ax4 = fig.add_subplot(gs[1, :])
    self._plot_sample_activations(ax4)
    
    plt.tight_layout()
    plt.show()

def _plot_sparsity_pattern(self, ax):
    """Plot sparsity pattern of W with better visibility."""
    sparse_viz = (self.W != 0).astype(float)
    im = ax.imshow(sparse_viz, aspect='auto', cmap='Blues')
    ax.set_title('Sparsity Pattern of W')
    ax.set_xlabel('Sample index')
    ax.set_ylabel('Concept index')
    
    # Add zoom inset for better detail
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    axins = inset_axes(ax, width="40%", height="40%", 
                      bbox_to_anchor=(1.05, .6, .5, .4),
                      bbox_transform=ax.transAxes)
    axins.imshow(sparse_viz[:, :50], aspect='auto', cmap='Blues')
    axins.set_title('First 50 samples')
    axins.set_xticks([])
    axins.set_yticks([])

def _plot_concept_correlations(self, ax):
    """Plot concept correlation matrix."""
    gram = self.C.T @ self.C
    im = ax.imshow(gram, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_title('Concept Correlations (C^T C)')
    plt.colorbar(im, ax=ax)

def _plot_concept_usage(self, ax):
    """Plot histogram of concept usage."""
    usage = np.mean(self.W != 0, axis=1)
    ax.bar(np.arange(self.k), usage)
    ax.set_title('Concept Usage Frequency')
    ax.set_xlabel('Concept index')
    ax.set_ylabel('Usage frequency')

def _plot_sample_activations(self, ax):
    """Plot activation patterns for a few samples."""
    n_samples = 5
    sample_indices = self.rng.choice(self.m, n_samples, replace=False)
    
    for i, idx in enumerate(sample_indices):
        activations = self.W[:, idx]
        nonzero_idx = np.nonzero(activations)[0]
        ax.scatter([idx] * len(nonzero_idx), nonzero_idx, 
                  s=np.abs(activations[nonzero_idx]) * 100,
                  alpha=0.6, label=f'Sample {i+1}')
    
    ax.set_title('Activation Patterns for Random Samples')
    ax.set_xlabel('Sample index')
    ax.set_ylabel('Concept index')
    ax.legend()

def visualize_comparison(self, other_datasets: Dict['SyntheticDataset'], 
                        figure_size=(15, 4)) -> None:
    """
    Compare sparsity patterns across different datasets.
    
    Args:
        other_datasets: Dict of {name: dataset} pairs to compare
    """
    n_datasets = len(other_datasets) + 1
    fig, axes = plt.subplots(1, n_datasets, figsize=figure_size)
    
    # Plot current dataset
    self._plot_sparsity_pattern(axes[0])
    axes[0].set_title('Current Dataset')
    
    # Plot other datasets
    for i, (name, dataset) in enumerate(other_datasets.items(), 1):
        dataset._plot_sparsity_pattern(axes[i])
        axes[i].set_title(name)
    
    plt.tight_layout()
    plt.show()