"""
Shared training and evaluation utilities for adversarial training.

This module contains common functions used across different benchmarks and test scripts
for training and evaluating models with adversarial examples.
"""

import copy
import torch
import torch.nn as nn
import numpy as np
import random
import os
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from project_code.networks import get_network
from project_code.pgd_attack import pgd_attack_flexible

# --- SEEDING UTILITIES ---

def seed_everything(seed=42):
    """Set seeds for reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    """Seed individual workers for DataLoader."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# Global Generator for DataLoaders
def get_generator(seed=42):
    """Get a seeded generator for DataLoaders."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g

# --- DATA UTILITIES ---

def load_data(dataset_path: str, device='cpu'):
    """Load dataset from numpy file."""
    data = np.load(dataset_path)
    X, y = data["X"], data["y"]
    
    # Convert to tensors
    X = torch.tensor(X, dtype=torch.float32, device=device)
    y = torch.tensor(y, dtype=torch.long, device=device)
    
    return X, y

def load_and_split_data(dataset_path: str, test_size: float = 0.2, device='cpu'):
    """Load dataset and split into train/validation sets."""
    data = np.load(dataset_path)
    X, y = data["X"], data["y"]
    
    # Stratified split with fixed random_state
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Convert to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train = torch.tensor(y_train, dtype=torch.long, device=device)
    X_val = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val = torch.tensor(y_val, dtype=torch.long, device=device)
    
    return X_train, X_val, y_train, y_val

# --- MODEL UTILITIES ---

def create_model(spec, initialize_encoder=True, device='cpu'):
    """Create encoder + classifier model from spec."""
    encoder = get_network(
        spec.input.encoder_descriptor,
        in_dim=spec.input.total_num_features,
        num_class=50,
        weight_path="" if initialize_encoder else (
            spec.input.weights_path if hasattr(spec.input, 'weights_path') else ""
        ),
        device=device,
        train=True
    )
    
    if initialize_encoder:
        # Xavier initialization
        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        encoder.apply(init_weights)
    
    latent_dim = int(spec.input.encoder_descriptor.split("_")[-1])
    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=latent_dim,
        num_class=2,
        weight_path=spec.classifier.weight_path,
        device=device
    )
    
    model = nn.Sequential(encoder, classifier).to(device)
    return model, encoder, classifier
def load_base_model(spec, device='cpu'):
    """Create model from pre-trained weights."""
    return create_model(spec, initialize_encoder=False, device=device)

# --- TRAINING FUNCTIONS ---

def train_adversarial(encoder, classifier, X_train, y_train, continuous_features, 
                     categorical_features, epsilons, num_epochs=10, batch_size=64, 
                     lr=0.001, lam=1.0, attack_steps=10, step_size=None, use_soft_argmax=False,
                     target_clean_acc=None, target_adv_acc=None, adaptive_lambda=False,
                     device='cpu', verbose=True):
    """
    Train encoder with adversarial training.
    
    Args:
        encoder: Encoder network
        classifier: Classifier network
        X_train: Training data
        y_train: Training labels
        continuous_features: List of continuous feature indices
        categorical_features: List of categorical feature groups
        epsilons: Epsilon tensor for perturbations [num_neighborhoods, num_features]
        num_epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        lam: Lambda weight for adversarial loss
        lam: Lambda weight for adversarial loss
        attack_steps: Number of PGD steps during training
        step_size: Step size for PGD attack (default: None/Auto)
        use_soft_argmax: Whether to use soft argmax for categorical features
        target_clean_acc: Target clean accuracy (for adaptive lambda)
        target_adv_acc: Target adversarial accuracy (for adaptive lambda)
        adaptive_lambda: Whether to adaptively adjust lambda
        device: Device to use
        verbose: Whether to print progress
    
    Returns:
        Trained encoder
    """
    model = nn.Sequential(encoder, classifier).to(device)
    dataset = TensorDataset(X_train, y_train)
    
    g = get_generator()
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        worker_init_fn=seed_worker, generator=g
    )
    
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(reduction='none')
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    
    current_lam = lam
    
    best_robust_acc = -float('inf')
    best_encoder_state = copy.deepcopy(encoder.state_dict())
    for epoch in range(num_epochs):
        model.train()
        total_clean, total_adv, correct_clean, correct_adv, total = 0.0, 0.0, 0, 0, 0
        
        for X_batch, y_batch in loader:
            # Generate adversarial examples
            model.eval()
            X_adv_all = pgd_attack_flexible(
                model, X_batch, y_batch, continuous_features, categorical_features,
                epsilons, attack_steps, step_size=step_size, num_restarts=1, device=device,
                use_soft_argmax=use_soft_argmax
            )
            model.train()
            
            num_neighborhoods = X_adv_all.size(0)
            batch_size_curr = X_batch.size(0)
            
            # Combined training
            optimizer.zero_grad()
            
            # Clean loss
            out_clean = model(X_batch)
            loss_clean = criterion(out_clean, y_batch).mean()
            
            # Adversarial loss (Worst Case)
            X_adv_flat = X_adv_all.view(-1, X_batch.size(1))
            y_adv_flat = y_batch.repeat(num_neighborhoods)
            
            out_adv_flat = model(X_adv_flat)
            loss_adv_flat = criterion(out_adv_flat, y_adv_flat)
            
            # Reshape loss back to [N, B] to find max per sample
            loss_adv_reshaped = loss_adv_flat.view(num_neighborhoods, batch_size_curr)
            loss_adv_worst, _ = loss_adv_reshaped.max(dim=0)
            loss_adv = loss_adv_worst.mean()
            
            loss = loss_clean + current_lam * loss_adv
            loss.backward()
            optimizer.step()
            
            # Stats
            total_clean += loss_clean.item() * batch_size_curr
            total_adv += loss_adv.item() * batch_size_curr
            
            correct_clean += (out_clean.argmax(dim=1) == y_batch).sum().item()
            
            # Robust Accuracy: correct for ALL neighborhoods
            out_adv_reshaped = out_adv_flat.argmax(dim=1).view(num_neighborhoods, batch_size_curr)
            y_batch_expanded = y_batch.unsqueeze(0).expand(num_neighborhoods, -1)
            correct_matrix = (out_adv_reshaped == y_batch_expanded)
            robust_correct = correct_matrix.all(dim=0).sum().item()
            
            correct_adv += robust_correct
            total += batch_size_curr
        
        # Calculate current accuracies
        current_clean_acc = correct_clean / total
        current_adv_acc = correct_adv / total

        # Model selection based on custom metric if targets are provided
        if target_clean_acc is not None and target_adv_acc is not None:
            # Metric from task spec:
            # max(0, clean - target_clean)^0.9 * max(0, adv - target_adv)^1.1 + min(0, clean - target_clean) + min(0, adv - target_adv)
            
            clean_diff = current_clean_acc - target_clean_acc
            adv_diff = current_adv_acc - target_adv_acc
            
            score = (max(0, clean_diff)**0.95) * (max(0, adv_diff)**1.1) + min(0, clean_diff) + min(0, adv_diff)
            
            if score > best_robust_acc: # reusing variable name for score to minimize changes, though semantically it's now "best_score"
                best_robust_acc = score
                best_encoder_state = copy.deepcopy(encoder.state_dict())
                print(f"New best score: {best_robust_acc:.4f}")
                print(f'Clean: {current_clean_acc:.2%}, Robust Adv: {current_adv_acc:.2%}')
                
            current_metric = score
        else:
            # Fallback to maximizing adversarial accuracy
            if current_adv_acc > best_robust_acc:
                best_robust_acc = current_adv_acc
                best_encoder_state = copy.deepcopy(encoder.state_dict())
            current_metric = current_adv_acc
        
        # Adaptive lambda adjustment
        if adaptive_lambda and target_clean_acc is not None and target_adv_acc is not None:
            clean_gap = target_clean_acc - current_clean_acc
            adv_gap = target_adv_acc - current_adv_acc
            
            if abs(clean_gap) > 0.01 or abs(adv_gap) > 0.01:
                if adv_gap > clean_gap:
                    current_lam = min(current_lam * 1.1, 2.0)
                else:
                    current_lam = max(current_lam * 0.9, 0.1)
        
        if verbose and (epoch % 5 == 0 or epoch == num_epochs - 1):
            if adaptive_lambda:
                print(f"  Epoch {epoch+1}/{num_epochs} - Clean: {current_clean_acc:.2%}, "
                      f"Robust Adv: {current_adv_acc:.2%}, Lambda: {current_lam:.3f}, Metric: {current_metric:.4f}")
            else:
                print(f"  Epoch {epoch+1}/{num_epochs} - Clean: {current_clean_acc:.2%}, "
                      f"Robust Adv: {current_adv_acc:.2%}, Metric: {current_metric:.4f}")
    
    encoder.load_state_dict(best_encoder_state)
    model.eval()
    return encoder

# --- EVALUATION FUNCTIONS ---

def evaluate_model(model, X_val, y_val, continuous_features, categorical_features,
                  epsilons, attack_steps=40, step_size=None, attack_restarts=3, use_soft_argmax=False,
                  batch_size=64, device='cpu', verbose=False):
    """
    Evaluate model on validation set with clean and adversarial examples.
    
    Args:
        model: Model to evaluate
        X_val: Validation data
        y_val: Validation labels
        continuous_features: List of continuous feature indices
        categorical_features: List of categorical feature groups
        epsilons: Epsilon tensor for perturbations
        epsilons: Epsilon tensor for perturbations
        attack_steps: Number of PGD steps
        step_size: Step size for PGD attack (default: None/Auto)
        attack_restarts: Number of PGD restarts
        use_soft_argmax: Whether to use soft argmax for categorical features
        batch_size: Batch size
        device: Device to use
        verbose: Whether to print progress
    
    Returns:
        Tuple of (clean_accuracy, adversarial_accuracy)
    """
    model.eval()
    dataset = TensorDataset(X_val, y_val)
    
    g = get_generator()
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        worker_init_fn=seed_worker, generator=g
    )
    
    total_clean_correct, total_adv_correct, total = 0, 0, 0
    
    iterator = loader
    if verbose:
        from tqdm import tqdm
        iterator = tqdm(loader, desc="Evaluating")
    
    for X_batch, y_batch in iterator:
        # Clean accuracy
        with torch.no_grad():
            out_clean = model(X_batch)
            total_clean_correct += (out_clean.argmax(dim=1) == y_batch).sum().item()
        
        # Adversarial accuracy (Worst Case / Robustness)
        X_adv_all = pgd_attack_flexible(
            model, X_batch, y_batch, continuous_features, categorical_features,
            epsilons, attack_steps, step_size=step_size, num_restarts=attack_restarts, device=device,
            use_soft_argmax=use_soft_argmax
        )
        
        num_neighborhoods = X_adv_all.size(0)
        batch_size_curr = X_batch.size(0)
        
        with torch.no_grad():
            X_adv_flat = X_adv_all.view(-1, X_batch.size(1))
            out_adv_flat = model(X_adv_flat)
            
            out_adv_reshaped = out_adv_flat.argmax(dim=1).view(num_neighborhoods, batch_size_curr)
            y_batch_expanded = y_batch.unsqueeze(0).expand(num_neighborhoods, -1)
            
            # Check correctness for each neighborhood
            correct_matrix = (out_adv_reshaped == y_batch_expanded)
            
            # Robust if correct for ALL neighborhoods
            robust_correct = correct_matrix.all(dim=0).sum().item()
            
            total_adv_correct += robust_correct
        
        total += X_batch.size(0)
    
    clean_acc = total_clean_correct / total
    adv_acc = total_adv_correct / total
    return clean_acc, adv_acc

def compute_clean_accuracy(model, X, y, batch_size=64, device='cpu'):
    """Compute clean accuracy only (for quick evaluation)."""
    model.eval()
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    total_correct = 0
    total = 0
    
    with torch.no_grad():
        for X_batch, y_batch in loader:
            outputs = model(X_batch)
            total_correct += (outputs.argmax(dim=1) == y_batch).sum().item()
            total += X_batch.size(0)
    
    return total_correct / total
