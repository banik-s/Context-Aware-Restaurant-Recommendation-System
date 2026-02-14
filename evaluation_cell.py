# Add this cell after the training cell to evaluate the model comprehensively

print("\n" + "="*80)
print("COMPREHENSIVE MODEL EVALUATION")
print("="*80)

# Load best model
model.load_state_dict(torch.load('../models/graph/restaurant_gnn.pt'))
model.eval()
rating_predictor.eval()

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
    
    # R² score
    from sklearn.metrics import r2_score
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
    
    # Within 0.25 stars
    val_acc_025 = np.mean(np.abs(val_preds - val_true) <= 0.25) * 100
    print(f"  Within +/-0.25 stars: {val_acc_025:.2f}%")
    
    # Within 0.5 stars
    val_acc_05 = np.mean(np.abs(val_preds - val_true) <= 0.5) * 100
    print(f"  Within +/-0.5 stars: {val_acc_05:.2f}%")
    
    # Within 1.0 stars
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
    
    # Prediction range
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
