import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from scASprofiler.utils import set_seed
from scASprofiler.data import load_and_preprocess_single_view
from scASprofiler.models import SingleViewAutoencoder
from scASprofiler.train import train_single_view_model

# data path
expr_path = '/home/lzf/lzfwork/base_dataset/Rworkspace/test/romanov/gene-counts.csv'
annotation_path = '/home/lzf/lzfwork/base_dataset/Rworkspace/test/romanov/Barcode.csv'

def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load single-view data
    expr_data, labels, num_classes, expr_matrix_t, _, _ = load_and_preprocess_single_view(expr_path, annotation_path)
    expr_data = expr_data.to(device)
    labels = labels.to(device)

    # Model parameters
    input_dim = expr_data.shape[1]
    hidden_dims = [1024, 512, 256]
    latent_dim = 128
    batch_size = 32
    num_epochs = 20
    learning_rate = 0.00008
    alpha = 1.9
    beta = 1.15

    # Train a single-view model
    model = SingleViewAutoencoder(input_dim, hidden_dims, latent_dim, num_classes).to(device)
    dataset = TensorDataset(expr_data, labels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(42))
    train_single_view_model(model, dataloader, num_epochs, learning_rate, alpha, beta, "gene_expression")

    # Save the reconstruction results
    model.eval()
    with torch.no_grad():
        expr_recon = model(expr_data)[0]
    pd.DataFrame(expr_recon.cpu().numpy(), index=expr_matrix_t.index, columns=expr_matrix_t.columns).to_csv('gene_reconstructed_ablation.csv')

if __name__ == "__main__":
    main()