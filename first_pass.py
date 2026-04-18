from generate_synthetic import SyntheticDataset

# Create dataset
dataset = SyntheticDataset(n=50, k=100, m=1000, random_seed=42)

#sparsity_types = ['uniform', 'variable_density', 'block', 'hierarchical', 'mutually_exclusive']
sparsity_types = ['uniform']

# Generate different types of data
for sparsity_type in sparsity_types:
    data = dataset.generate(sparsity_type=sparsity_type)
    print(f"\nStats for {sparsity_type} sparsity:")
    stats = data.get_stats()
    print(f"Sparsity level: {stats['W_sparsity']['sparsity_level']:.3f}")
    print(f"Average active concepts per sample: {stats['W_sparsity']['avg_active_per_sample']:.3f}")
    
    # Visualize sparsity pattern
    data.visualize_W(f"{sparsity_type.capitalize()} Sparsity Pattern")