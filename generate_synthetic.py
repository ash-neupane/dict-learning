import numpy as np
from typing import Optional, Dict, List, Union
import matplotlib.pyplot as plt

class SyntheticDataset:
    def __init__(self, n: int = 50, k: int = 100, m: int = 1000, random_seed: int = 42):
        """
        Initialize synthetic dataset generator for matrix factorization.
        
        Args:
            n: dimension of activation space
            k: number of concepts
            m: number of samples
            random_seed: seed for reproducibility
        """
        self.n = n
        self.k = k
        self.m = m
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)
        
        # Matrices
        self.C = None  # concept matrix (n x k)
        self.W = None  # weight matrix (k x m)
        self.A = None  # activation matrix (n x m)
        
    def generate(self, 
                 sparsity_type: str = 'uniform',
                 sparsity_params: Optional[Dict] = None,
                 use_perfect_orthogonal: bool = True,
                 noise_level: float = 0.0,
                 new_seed: Optional[int] = None) -> 'SyntheticDataset':
        """
        Generate synthetic dataset with specified properties.
        
        Args:
            sparsity_type: one of ['uniform', 'variable_density', 'block', 
                                 'hierarchical', 'mutually_exclusive']
            sparsity_params: dictionary of parameters for chosen sparsity type
            use_perfect_orthogonal: if True, generate perfect orthonormal C
            noise_level: std of Gaussian noise (0 for no noise)
            new_seed: if provided, creates new random state
            
        Returns:
            self (for method chaining)
        """
        # Update random state if new seed provided
        if new_seed is not None:
            self.random_seed = new_seed
            self.rng = np.random.default_rng(new_seed)
        
        # Set default parameters if none provided
        if sparsity_params is None:
            sparsity_params = self._get_default_params(sparsity_type)
        
        # Generate matrices
        self.C = self._generate_concept_matrix(use_perfect_orthogonal)
        
        sparsity_generators = {
            'uniform': self._generate_uniform_W,
            'variable_density': self._generate_variable_density_W,
            'block': self._generate_block_W,
            'hierarchical': self._generate_hierarchical_W,
            'mutually_exclusive': self._generate_mutually_exclusive_W
        }
        
        if sparsity_type not in sparsity_generators:
            raise ValueError(f"Unknown sparsity type: {sparsity_type}")
            
        self.W = sparsity_generators[sparsity_type](sparsity_params)
        
        # Generate activation matrix with optional noise
        self.A = self.C @ self.W
        if noise_level > 0:
            self.A += self.rng.normal(0, noise_level, self.A.shape)
            
        return self
    
    def _get_default_params(self, sparsity_type: str) -> Dict:
        """Return default parameters for each sparsity type."""
        defaults = {
            'uniform': {
                'sparsity_level': 0.1
            },
            'variable_density': {
                'alpha': 2.0,
                'avg_active': 5
            },
            'block': {
                'block_sizes': [20, 30, 25, 25]
            },
            'hierarchical': {
                'level_sizes': [10, 30, 60],
                'child_prob': 0.7
            },
            'mutually_exclusive': {
                'n_groups': 10,
                'group_activation_prob': 0.3
            }
        }
        return defaults[sparsity_type]
    
    def _generate_concept_matrix(self, perfect_orthogonal: bool) -> np.ndarray:
        """Generate concept matrix C."""
        if perfect_orthogonal:
            random_matrix = self.rng.standard_normal((max(self.n, self.k), self.k))
            C, _ = np.linalg.qr(random_matrix)
            return C[:self.n, :]  # take first n rows        
        else:
            raise NotImplementedError("Near-orthogonal case not implemented yet")
    
    def _generate_uniform_W(self, params: Dict) -> np.ndarray:
        """Generate uniform random sparse matrix."""
        mask = self.rng.binomial(1, params['sparsity_level'], (self.k, self.m))
        values = self.rng.standard_normal((self.k, self.m))
        return mask * values
    
    def _generate_variable_density_W(self, params: Dict) -> np.ndarray:
        """Generate variable density sparse matrix."""
        probabilities = 1 / np.power(np.arange(1, self.k + 1), params['alpha'])
        probabilities /= probabilities.sum()
        W = np.zeros((self.k, self.m))
        
        for j in range(self.m):
            n_active = self.rng.poisson(params['avg_active'])
            active = self.rng.choice(
                self.k, 
                size=min(n_active, self.k), 
                p=probabilities, 
                replace=False
            )
            W[active, j] = self.rng.standard_normal(len(active))
        return W
    
    def _generate_block_W(self, params: Dict) -> np.ndarray:
        """Generate block-structured sparse matrix."""
        block_sizes = params['block_sizes']
        if sum(block_sizes) != self.k:
            raise ValueError(f"Block sizes must sum to k ({self.k})")
            
        W = np.zeros((self.k, self.m))
        current_k = 0
        block_m = self.m // len(block_sizes)
        
        for block_size in block_sizes:
            for j in range(block_m):
                # Generate sparse block with ~20% non-zero entries
                n_active = max(1, block_size // 5)
                active = self.rng.choice(block_size, size=n_active, replace=False)
                W[current_k + active, j] = self.rng.standard_normal(n_active)
            current_k += block_size
            
        return W
    
    def _generate_hierarchical_W(self, params: Dict) -> np.ndarray:
        """Generate hierarchically structured sparse matrix."""
        level_sizes = params['level_sizes']
        child_prob = params['child_prob']
        
        if sum(level_sizes) != self.k:
            raise ValueError(f"Level sizes must sum to k ({self.k})")
            
        W = np.zeros((self.k, self.m))
        current_level_start = 0
        
        for j in range(self.m):
            # Activate some parent concepts (level 0)
            n_parents = max(1, level_sizes[0] // 5)
            active_parents = self.rng.choice(
                level_sizes[0], 
                size=n_parents, 
                replace=False
            )
            
            active = [current_level_start + p for p in active_parents]
            current_level_start += level_sizes[0]
            
            # For each active parent, probabilistically activate children
            for level in range(1, len(level_sizes)):
                level_start = sum(level_sizes[:level])
                for _ in active_parents:
                    if self.rng.random() < child_prob:
                        n_children = max(1, level_sizes[level] // 5)
                        children = self.rng.choice(
                            level_sizes[level], 
                            size=n_children, 
                            replace=False
                        )
                        active.extend(level_start + children)
                        
            W[active, j] = self.rng.standard_normal(len(active))
            
        return W
    
    def _generate_mutually_exclusive_W(self, params: Dict) -> np.ndarray:
        """Generate sparse matrix with mutually exclusive concepts."""
        n_groups = params['n_groups']
        group_activation_prob = params['group_activation_prob']
        
        # Create groups of approximately equal size
        group_size = self.k // n_groups
        remainder = self.k % n_groups
        
        W = np.zeros((self.k, self.m))
        current_idx = 0
        
        for j in range(self.m):
            for g in range(n_groups):
                if self.rng.random() < group_activation_prob:
                    size = group_size + (1 if g < remainder else 0)
                    start_idx = current_idx
                    end_idx = start_idx + size
                    
                    # Select one concept from the group
                    active = self.rng.integers(start_idx, end_idx)
                    W[active, j] = self.rng.standard_normal()
                    
                current_idx += size
                
        return W
    
    def get_stats(self) -> Dict:
        """Return statistics about the generated dataset."""
        return {
            'dimensions': (self.n, self.k, self.m),
            'C_orthogonality': self._compute_orthogonality(self.C),
            'W_sparsity': self._compute_sparsity_stats(self.W),
            'A_stats': self._compute_activation_stats(self.A)
        }
    
    def _compute_orthogonality(self, C: np.ndarray) -> Dict:
        """Compute orthogonality statistics of C."""
        gram = C.T @ C
        off_diag = gram - np.eye(self.k)
        return {
            'max_off_diagonal': np.max(np.abs(off_diag)),
            'avg_off_diagonal': np.mean(np.abs(off_diag)),
            'std_off_diagonal': np.std(np.abs(off_diag))
        }
    
    def _compute_sparsity_stats(self, W: np.ndarray) -> Dict:
        """Compute sparsity statistics of W."""
        return {
            'sparsity_level': 1 - np.count_nonzero(W) / W.size,
            'avg_active_per_sample': np.mean(np.count_nonzero(W, axis=0)),
            'concept_frequencies': np.mean(W != 0, axis=1)
        }
    
    def _compute_activation_stats(self, A: np.ndarray) -> Dict:
        """Compute statistics of the activation matrix."""
        return {
            'mean': np.mean(A),
            'std': np.std(A),
            'max': np.max(np.abs(A))
        }
    
    def visualize_W(self, title: Optional[str] = None) -> None:
        """Visualize the sparsity pattern of W."""
        plt.figure(figsize=(10, 6))
        plt.spy(self.W, markersize=1)
        plt.title(title or 'Sparsity Pattern of W')
        plt.xlabel('Sample index')
        plt.ylabel('Concept index')
        plt.show()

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
        _ = ax.imshow(sparse_viz, aspect='auto', cmap='Blues')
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

    def visualize_comparison(self, other_datasets: Dict[str, 'SyntheticDataset'], 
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