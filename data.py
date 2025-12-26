import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

def load_and_preprocess_multi_view(expr_path, en_path, annotation_path):
    """Multi-view data loading (gene + EN)"""
    expr_matrix = pd.read_csv(expr_path, index_col=0)
    en_matrix = pd.read_csv(en_path, index_col=0)
    annotations = pd.read_csv(annotation_path, index_col=0)

    # Transpose + take common samples
    expr_matrix_t = expr_matrix.T
    en_matrix_t = en_matrix.T
    common_samples = sorted(set(expr_matrix_t.index) & set(en_matrix_t.index) & set(annotations.index))
    expr_matrix_t = expr_matrix_t.loc[common_samples]
    en_matrix_t = en_matrix_t.loc[common_samples]
    annotations = annotations.loc[common_samples]

    # Normalization
    scaler_expr = MinMaxScaler(feature_range=(0, 1))
    expr_data_scaled = scaler_expr.fit_transform(expr_matrix_t)
    scaler_en = MinMaxScaler(feature_range=(0, 1))
    en_data_scaled = scaler_en.fit_transform(en_matrix_t)
    
    expr_data = torch.tensor(expr_data_scaled, dtype=torch.float32)
    en_data = torch.tensor(en_data_scaled, dtype=torch.float32)
    
    # Tag encoding
    label_encoder = {label: i for i, label in enumerate(annotations['celltype'].unique())}
    labels = torch.tensor(annotations['celltype'].map(label_encoder).values, dtype=torch.long)
    
    return expr_data, en_data, labels, len(label_encoder), expr_matrix_t, en_matrix_t, scaler_expr, scaler_en, annotations

def load_and_preprocess_single_view(data_path, annotation_path):
    """Single-view data loading (genes only)"""
    data_matrix = pd.read_csv(data_path, index_col=0)
    annotations = pd.read_csv(annotation_path, index_col=0)  
    data_matrix_t = data_matrix.T
    
    # Take common samples
    common_samples = sorted(set(data_matrix_t.index) & set(annotations.index))
    data_matrix_t = data_matrix_t.loc[common_samples]
    annotations = annotations.loc[common_samples]
    
    # Normalization
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data_matrix_t)
    data = torch.tensor(data_scaled, dtype=torch.float32)
    
    # Tag Encoding
    label_encoder = {label: i for i, label in enumerate(annotations['celltype'].unique())}
    labels = torch.tensor(annotations['celltype'].map(label_encoder).values, dtype=torch.long)
    
    return data, labels, len(label_encoder), data_matrix_t, scaler, annotations