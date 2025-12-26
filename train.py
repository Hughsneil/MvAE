import torch
import torch.optim as optim
import pickle
from .losses import multi_view_loss, single_view_loss

def train_model_self_attention(model, dataloader, num_epochs, learning_rate, alpha, beta):
    """Multi-view model training"""
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_history = []
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batch in dataloader:
            x1_batch, x2_batch, labels_batch = batch
            optimizer.zero_grad()
            x1_recon, x2_recon, logits, _, _, _ = model(x1_batch, x2_batch)
            loss = multi_view_loss(x1_batch, x2_batch, x1_recon, x2_recon, logits, labels_batch, alpha, beta)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
        avg_loss = total_loss / len(dataloader)
        loss_history.append(avg_loss)
        print(f"Multi-View Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")
    
    # Save loss + model
    with open('multi_view_loss_history.pkl', 'wb') as f:
        pickle.dump(loss_history, f)
    torch.save(model.state_dict(), 'multi_view_model.pth')
    return loss_history

def train_single_view_model(model, dataloader, num_epochs, learning_rate, alpha, beta, model_name):
    """Single-view model training"""
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_history = []
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batch in dataloader:
            x_batch, labels_batch = batch
            optimizer.zero_grad()
            x_recon, logits, _, _ = model(x_batch)
            loss = single_view_loss(x_batch, x_recon, logits, labels_batch, alpha, beta)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
        avg_loss = total_loss / len(dataloader)
        loss_history.append(avg_loss)
        print(f"{model_name} Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")
    
    # Save loss + model
    with open(f'{model_name}_loss_history.pkl', 'wb') as f:
        pickle.dump(loss_history, f)
    torch.save(model.state_dict(), f'{model_name}_model.pth')
    return loss_history