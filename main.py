import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, adjusted_rand_score, normalized_mutual_info_score
from itertools import product
from scASprofiler.utils import set_seed
from scASprofiler.data import load_and_preprocess_multi_view
from scASprofiler.models import ImprovedMultiViewAutoencoder
from scASprofiler.train import train_model_self_attention

# Data path
expr_path = '/home/lzf/lzfwork/base_dataset/Rworkspace/test/romanov/gene-counts.csv'
en_path = '/home/lzf/lzfwork/base_dataset/Rworkspace/test/romanov/en-counts.csv'
annotation_path = '/home/lzf/lzfwork/base_dataset/Rworkspace/test/romanov/Barcode.csv'

def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load multi-view data
    expr_data, en_data, labels, num_classes, expr_matrix_t, _, _, _, _ = load_and_preprocess_multi_view(expr_path, en_path, annotation_path)
    expr_data = expr_data.to(device)
    en_data = en_data.to(device)
    labels = labels.to(device)

    # Model parameters
    input_dim1 = expr_data.shape[1]
    input_dim2 = en_data.shape[1]
    hidden_dims = [1024, 512, 256]
    latent_dim1 = 128
    latent_dim2 = 128
    fusion_dim = 128
    num_epochs = 20
    learning_rate = 0.00008
    batch_size = 32

    # data loader
    dataset = TensorDataset(expr_data, en_data, labels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(42))

    # alpha/beta combination
    base_values = np.around(np.arange(0.5, 2.05, 0.05), decimals=2)
    combinations = np.array(list(product(base_values, base_values)))

    # Result record
    results = pd.DataFrame(columns=[
        'alpha', 'beta', 'self_attention_dbi', 'wo_self_attention_dbi',
        'self_attention_ari', 'wo_self_attention_ari', 'self_attention_nmi', 'wo_self_attention_nmi'
    ])

    for i, (alpha, beta) in enumerate(combinations):
        print(f"Training [{i+1}/{len(combinations)}]: alpha={alpha:.2f}, beta={beta:.2f}")
        set_seed(42)

        # Training a multi-view model with attention
        model = ImprovedMultiViewAutoencoder(input_dim1, input_dim2, hidden_dims, latent_dim1, latent_dim2, fusion_dim, num_classes).to(device)
        train_model_self_attention(model, dataloader, num_epochs, learning_rate, alpha, beta)

        # Obtain the reconstruction results
        model.eval()
        with torch.no_grad():
            x1_recon_full, _, _, _, _, _ = model(expr_data, en_data)
            rec_self_attention_expr = x1_recon_full.cpu().numpy()
        rec_self_attention_df = pd.DataFrame(rec_self_attention_expr, index=expr_matrix_t.index, columns=expr_matrix_t.columns)

        # (To be supplemented: training and reconstruction results of the model without attention)
        wo_rec_self_attention_df = None  # Reconstruction results replaced with non-attention models

        # Calculate evaluation metrics (ensure that wo_rec_self_attention_df is defined)
        if wo_rec_self_attention_df is not None:
            labels_np = labels.cpu().numpy()
            kmeans_self = KMeans(n_clusters=num_classes, random_state=42).fit(rec_self_attention_df)
            kmeans_wo = KMeans(n_clusters=num_classes, random_state=42).fit(wo_rec_self_attention_df)

            results.loc[i] = [
                alpha, beta,
                davies_bouldin_score(rec_self_attention_df, kmeans_self.labels_),
                davies_bouldin_score(wo_rec_self_attention_df, kmeans_wo.labels_),
                adjusted_rand_score(labels_np, kmeans_self.labels_),
                adjusted_rand_score(labels_np, kmeans_wo.labels_),
                normalized_mutual_info_score(labels_np, kmeans_self.labels_),
                normalized_mutual_info_score(labels_np, kmeans_wo.labels_)
            ]

        # Save results regularly
        if (i+1) % 10 == 0:
            results.to_csv(f'evaluation_results_{i+1}.csv', index=False)

    results.to_csv('final_evaluation_results.csv', index=False)

if __name__ == "__main__":
    main()