import torch
import numpy as np
from itertools import product

# ===================== Global basic configuration =====================
SEED = 42  
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  
NUM_WORKERS = 0  # Number of DataLoader threads (it is recommended to set 0 for Windows, and 4/8 for Linux)

# ===================== Data path configuration =====================
DATA_CONFIG = {
    # Main experimental data path
    "expr_path": "/home/lzf/lzfwork/base_dataset/Rworkspace/test/romanov/gene-counts.csv",
    "en_path": "/home/lzf/lzfwork/base_dataset/Rworkspace/test/romanov/en-counts.csv",
    "annotation_path": "/home/lzf/lzfwork/base_dataset/Rworkspace/test/romanov/Barcode.csv",
    
    # Output file path (reconstruction results/evaluation results)
    "main_recon_expr_path": "gene_reconstructed_scale.csv",
    "main_origin_expr_path": "gene_counts_scale.csv",
    "main_origin_en_path": "en_counts_scale.csv",
    "ablation_recon_expr_path": "gene_reconstructed_ablation.csv",
    "eval_results_path": "final_evaluation_results.csv",
    "eval_results_temp_prefix": "evaluation_results_"
}

# ===================== Model structure configuration =====================
MODEL_CONFIG = {
    # Multi-view autoencoder (main model)
    "hidden_dims": [1024, 512, 256],  # Encoder/Decoder hidden layer dimension
    "latent_dim1": 128,  # View 1 (expr) latent space dimension
    "latent_dim2": 128,  # View 2 (en) Latent Space Dimension
    "fusion_dim": 128,   # Fused latent space dimension
    "num_heads": 2,      # Number of attention heads (defined in the code but not actually used, retained)
    
    # Single-view autoencoder (ablation experiment)
    "single_view_latent_dim": 128
}

# ===================== 训练配置 =====================
TRAIN_CONFIG = {
    # Main experiment training parameters
    "num_epochs": 20,               # Number of training rounds
    "learning_rate": 0.00008,       # learning rate
    "batch_size": 32,               # batch size
    "alpha_beta_base_values": np.around(np.arange(0.5, 2.05, 0.05), decimals=2),  # alpha/beta traversal range
    "best_alpha": 1.9,              # Optimal alpha value
    "best_beta": 1.15,              # Optimal beta value
    
    # Ablation experiment training parameters (consistent with the main experiment, can be adjusted separately)
    "ablation_num_epochs": 20,
    "ablation_learning_rate": 0.00008,
    "ablation_batch_size": 32
}

# ===================== Evaluation configuration =====================
EVAL_CONFIG = {
    "kmeans_n_clusters": None,  # Number of clusters (automatically set to num_classes during runtime)
    "eval_metrics": [
        "davies_bouldin_score",  # DBI Index
        "adjusted_rand_score",   # ARI index
        "normalized_mutual_info_score"  # NMI indicator
        # "silhouette_score"  # Contour coefficient index of annotations
    ],
    "save_interval": 10  # Interval for regular saving of evaluation results (every N alpha/beta combinations)
}

# ===================== Utility functions (optional, reuse general functions in the code) =====================
def set_seed(seed=SEED):
    """Fix the random seed to ensure the reproducibility of the experiment"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Generate alpha/beta combinations (reusing code logic)
def get_alpha_beta_combinations():
    """Generate traversal combinations of alpha and beta"""
    combinations = np.array(list(product(TRAIN_CONFIG["alpha_beta_base_values"], 
                                         TRAIN_CONFIG["alpha_beta_base_values"])))
    return np.around(combinations, decimals=2)