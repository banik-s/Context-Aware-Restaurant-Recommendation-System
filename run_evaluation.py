#!/usr/bin/env python3
"""
Run evaluation on the trained GNN model to get accuracy metrics.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
import pickle
from sklearn.metrics import r2_score

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Define model architecture (must match training)
class RestaurantGCN(nn.Module):
    def __init__(self, num_features, hidden_dim=128, num_layers=2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # Input layer
        self.convs.append(GCNConv(num_features, hidden_dim))
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Hidden layers
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
    
    def forward(self, x, edge_index):
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            x = conv(x, edge_index)
            x = bn(x)
            x = torch.relu(x)
            x = torch.dropout(x, p=0.3, train=self.training)
        return x

class RatingPredictor(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.fc3 = nn.Linear(32, 1)
        
    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.dropout(x, p=0.3, train=self.training)
        x = torch.relu(self.bn2(self.fc2(x)))
        x = torch.dropout(x, p=0.3, train=self.training)
        x = torch.sigmoid(self.fc3(x))
        return x

print("Loading data and models...")

# Load data
df = pd.read_csv('data/processed/restaurants_clean.csv')
with open('data/processed/graph_data.pkl', 'rb') as f:
    graph_data = pickle.load(f)

# Extract graph components
node_features = graph_data['node_features'].to(device)
edge_index = graph_data['edge_index'].to(device)
num_restaurants = graph_data['num_restaurants']

# Get rating labels
rating_labels = torch.tensor(df['rating_numeric'].values, dtype=torch.float32).to(device)
rating_min, rating_max = rating_labels.min().item(), rating_labels.max().item()

# Create train/val masks (80/20 split) - same as training
num_restaurants = len(df)
np.random.seed(42)
indices = np.random.permutation(num_restaurants)
train_size = int(0.8 * num_restaurants)
train_indices = indices[:train_size]
val_indices = indices[train_size:]

train_mask = torch.zeros(num_restaurants, dtype=torch.bool).to(device)
val_mask = torch.zeros(num_restaurants, dtype=torch.bool).to(device)
train_mask[train_indices] = True
val_mask[val_indices] = True

# Initialize models
num_features = node_features.shape[1]
model = RestaurantGCN(num_features, hidden_dim=128, num_layers=2).to(device)
rating_predictor = RatingPredictor(128).to(device)

# Load trained weights
model.load_state_dict(torch.load('models/graph/restaurant_gnn.pt', map_location=device))
rating_predictor.load_state_dict(torch.load('models/graph/rating_predictor.pt', map_location=device))

model.eval()
rating_predictor.eval()

print("Running evaluation...")
print("\n" + "="*80)
print("COMPREHENSIVE MODEL EVALUATION")
print("="*80)

with torch.no_grad():
    # Get predictions
    embeddings = model(node_features, edge_index)
    restaurant_embeddings = embeddings[:num_restaurants]
    rating_preds_normalized = rating_predictor(restaurant_embeddings).squeeze()
    
    # Denormalize predictions back to original scale
    rating_preds = rating_preds_normalized * (rating_max - rating_min) + rating_min
    rating_true = rating_labels
    
    # Calculate metrics on training set
    train_preds = rating_preds[train_mask].cpu().numpy()
    train_true = rating_true[train_mask].cpu().numpy()
    
    train_mae = np.mean(np.abs(train_preds - train_true))
    train_rmse = np.sqrt(np.mean((train_preds - train_true)**2))
    train_mse = np.mean((train_preds - train_true)**2)
    train_r2 = r2_score(train_true, train_preds)
    
    # Calculate metrics on validation set
    val_preds = rating_preds[val_mask].cpu().numpy()
    val_true = rating_true[val_mask].cpu().numpy()
    
    val_mae = np.mean(np.abs(val_preds - val_true))
    val_rmse = np.sqrt(np.mean((val_preds - val_true)**2))
    val_mse = np.mean((val_preds - val_true)**2)
    val_r2 = r2_score(val_true, val_preds)
    
    print("\nTRAINING SET METRICS:")
    print(f"  Samples: {len(train_preds):,}")
    print(f"  MAE (Mean Absolute Error): {train_mae:.4f} stars")
    print(f"  RMSE (Root Mean Squared Error): {train_rmse:.4f} stars")
    print(f"  MSE (Mean Squared Error): {train_mse:.4f}")
    print(f"  R-squared Score: {train_r2:.4f} (1.0 = perfect)")
    
    print("\nVALIDATION SET METRICS:")
    print(f"  Samples: {len(val_preds):,}")
    print(f"  MAE (Mean Absolute Error): {val_mae:.4f} stars")
    print(f"  RMSE (Root Mean Squared Error): {val_rmse:.4f} stars")
    print(f"  MSE (Mean Squared Error): {val_mse:.4f}")
    print(f"  R-squared Score: {val_r2:.4f} (1.0 = perfect)")
    
    # Accuracy within thresholds
    print("\nPREDICTION ACCURACY:")
    
    val_acc_025 = np.mean(np.abs(val_preds - val_true) <= 0.25) * 100
    print(f"  Within +/-0.25 stars: {val_acc_025:.2f}%")
    
    val_acc_05 = np.mean(np.abs(val_preds - val_true) <= 0.5) * 100
    print(f"  Within +/-0.5 stars: {val_acc_05:.2f}%")
    
    val_acc_10 = np.mean(np.abs(val_preds - val_true) <= 1.0) * 100
    print(f"  Within +/-1.0 star: {val_acc_10:.2f}%")
    
    # Error distribution
    errors = np.abs(val_preds - val_true)
    print("\nERROR DISTRIBUTION:")
    print(f"  Min error: {errors.min():.4f} stars")
    print(f"  25th percentile: {np.percentile(errors, 25):.4f} stars")
    print(f"  Median error: {np.median(errors):.4f} stars")
    print(f"  75th percentile: {np.percentile(errors, 75):.4f} stars")
    print(f"  Max error: {errors.max():.4f} stars")
    
    print("\nPREDICTION STATISTICS:")
    print(f"  True ratings range: [{val_true.min():.2f}, {val_true.max():.2f}]")
    print(f"  Predicted ratings range: [{val_preds.min():.2f}, {val_preds.max():.2f}]")
    print(f"  True ratings mean: {val_true.mean():.2f}")
    print(f"  Predicted ratings mean: {val_preds.mean():.2f}")

print("\n" + "="*80)
print("MODEL EVALUATION COMPLETE!")
print("="*80)

# Sample predictions
print("\nSAMPLE PREDICTIONS (First 10 validation restaurants):")
print("-"*80)
val_indices_sample = np.where(val_mask.cpu().numpy())[0][:10]
for i, idx in enumerate(val_indices_sample, 1):
    true_rating = rating_true[idx].item()
    pred_rating = rating_preds[idx].item()
    error = abs(pred_rating - true_rating)
    
    print(f"{i}. {df.iloc[idx]['name']}")
    print(f"   True: {true_rating:.2f} stars | Predicted: {pred_rating:.2f} stars | Error: {error:.2f}")
    print(f"   Cuisines: {df.iloc[idx]['cuisines']}")
    print()
