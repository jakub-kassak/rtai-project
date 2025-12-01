import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

EVAL_K = 60
TRAIN_K = 10
EVAL_RESTARTS = 5
TRAIN_RESTARTS = 1

def pgd_attack_simple(
    model: nn.Module,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    continuous_features: List[int],
    categorical_features: List[List[int]],
    epsilon: float,
    num_steps: int = 40,
    step_size: float = None,
    num_restarts: int = 1,
    device: str = "cpu",
    use_soft_argmax: bool = False
) -> torch.Tensor:
    """
    Simple PGD attack.
    
    For continuous features: perturb within [x_orig - eps, x_orig + eps]
    For categorical features: allow values in [0, 1] during optimization,
                             then apply argmax per group at the end
    
    Args:
        model: The model to attack
        x_batch: Input batch [batch_size, num_features]
        y_batch: True labels [batch_size]
        continuous_features: List of continuous feature indices
        categorical_features: List of lists, each inner list is a categorical group
        epsilon: L_inf epsilon for continuous features
        num_steps: Number of PGD steps
        step_size: Step size (default: 2.5 * epsilon / num_steps)
        num_restarts: Number of random restarts
        device: Device to run on
        use_soft_argmax: If True, use softmax for categorical features instead of hard argmax
    
    Returns:
        Adversarial examples [batch_size, num_features]
    """
    if step_size is None:
        step_size = 2.5 * epsilon / num_steps
    
    batch_size = x_batch.size(0)
    num_features = x_batch.size(1)
    
    # Flatten categorical feature indices
    cat_indices = []
    for group in categorical_features:
        cat_indices.extend(group)
    
    best_adv = x_batch.clone()
    best_loss = torch.zeros(batch_size, device=device) - float('inf')
    
    for restart in range(num_restarts):
        # Random initialization
        x_adv = x_batch.clone().detach()
        
        # Add random perturbation for continuous features
        if len(continuous_features) > 0:
            noise = torch.empty_like(x_adv[:, continuous_features])
            noise.uniform_(-epsilon, epsilon)
            x_adv[:, continuous_features] = x_batch[:, continuous_features] + noise
            # Clamp to valid range for continuous features
            x_adv[:, continuous_features] = torch.clamp(
                x_adv[:, continuous_features],
                x_batch[:, continuous_features] - epsilon,
                x_batch[:, continuous_features] + epsilon
            )
        
        # Random initialization for categorical features
        for group in categorical_features:
            # Random values in [0, 1], normalized to sum to 1
            random_vals = torch.rand(batch_size, len(group), device=device)
            random_vals = random_vals / random_vals.sum(dim=1, keepdim=True)
            x_adv[:, group] = random_vals
        
        # PGD iterations
        for step in range(num_steps):
            x_adv.requires_grad_(True)
            
            # Forward pass
            outputs = model(x_adv)
            loss = F.cross_entropy(outputs, y_batch, reduction='sum')
            
            # Backward pass
            model.zero_grad()
            loss.backward()
            
            with torch.no_grad():
                # Gradient ascent (maximize loss)
                grad_sign = x_adv.grad.sign()
                x_adv = x_adv + step_size * grad_sign
                
                # Project continuous features to epsilon ball
                if len(continuous_features) > 0:
                    x_adv[:, continuous_features] = torch.clamp(
                        x_adv[:, continuous_features],
                        x_batch[:, continuous_features] - epsilon,
                        x_batch[:, continuous_features] + epsilon
                    )
                
                # Project categorical features to [0, 1]
                if len(cat_indices) > 0:
                    x_adv[:, cat_indices] = torch.clamp(x_adv[:, cat_indices], 0.0, 1.0)
                
                x_adv = x_adv.detach()
        
        # Evaluate final loss for this restart
        with torch.no_grad():
            final_outputs = model(x_adv)
            final_loss = F.cross_entropy(final_outputs, y_batch, reduction='none')
            
            # Update best adversarial examples
            update_mask = final_loss > best_loss
            best_adv[update_mask] = x_adv[update_mask]
            best_loss[update_mask] = final_loss[update_mask]
    
    # Post-process: Apply argmax to categorical features
    with torch.no_grad():
        for group in categorical_features:
            group_vals = best_adv[:, group]
            if use_soft_argmax:
                # Soft argmax: sample from softmax probabilities
                probs = F.softmax(group_vals, dim=1)
                sampled_idx = torch.multinomial(probs, num_samples=1).squeeze(1)
                best_adv[:, group] = 0.0
                # Set the sampled index to 1 for each sample
                for i in range(batch_size):
                    best_adv[i, group[sampled_idx[i]]] = 1.0
            else:
                # Hard argmax: use one-hot encoding
                max_idx = group_vals.argmax(dim=1)
                best_adv[:, group] = 0.0
                # Set the selected index to 1 for each sample
                for i in range(batch_size):
                    best_adv[i, group[max_idx[i]]] = 1.0
    
    return best_adv

def pgd_attack_flexible(
    model: nn.Module,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    continuous_features: List[int],
    categorical_features: List[List[int]],
    epsilon: torch.Tensor,
    num_steps: int = 40,
    step_size: float = None,
    num_restarts: int = 1,
    device: str = "cpu",
    use_soft_argmax: bool = True
) -> torch.Tensor:
    """
    Flexible PGD attack with tensor epsilon.
    
    Args:
        model: The model to attack
        x_batch: Input batch [batch_size, num_features]
        y_batch: True labels [batch_size]
        continuous_features: List of continuous feature indices
        categorical_features: List of lists, each inner list is a categorical group
        epsilon: Perturbation budget [num_neighborhoods, num_features]
                 For continuous: value is the epsilon radius
                 For categorical: 1.0 means free to change, 0.0 means fixed
        num_steps: Number of PGD steps
        step_size: Step size
        num_restarts: Number of random restarts
        device: Device to run on
        use_soft_argmax: If True, use softmax for categorical features instead of hard argmax
    
    Returns:
        Adversarial examples [num_neighborhoods, batch_size, num_features]
    """
    num_neighborhoods = epsilon.size(0)
    batch_size = x_batch.size(0)
    num_features = x_batch.size(1)
    
    # Expand inputs for all neighborhoods
    # x_batch: [B, D] -> [N, B, D] -> [N*B, D]
    x_expanded = x_batch.unsqueeze(0).expand(num_neighborhoods, -1, -1).reshape(-1, num_features)
    y_expanded = y_batch.unsqueeze(0).expand(num_neighborhoods, -1).reshape(-1)
    
    # Expand epsilon: [N, D] -> [N, B, D] -> [N*B, D]
    eps_expanded = epsilon.unsqueeze(1).expand(-1, batch_size, -1).reshape(-1, num_features)
    
    if step_size is None:
        # Heuristic step size, taking max epsilon for continuous features as reference
        # This is a bit arbitrary for mixed epsilons, but we need some default
        max_eps = eps_expanded.max().item()
        step_size = 2.5 * max_eps / num_steps if max_eps > 0 else 0.01

    # Flatten categorical feature indices
    cat_indices = []
    for group in categorical_features:
        cat_indices.extend(group)
    
    # Calculate constraints
    # For continuous: [x - eps, x + eps]
    # For categorical: if eps=1, [0, 1], else [x, x] (fixed)
    
    x_min = x_expanded - eps_expanded
    x_max = x_expanded + eps_expanded
    
    # Fix categorical constraints
    if len(cat_indices) > 0:
        # Clamp categorical bounds to [0, 1]
        # If eps was 0, x_min=x_max=x, so it's fixed.
        # If eps was 1, x_min=x-1 (likely <0), x_max=x+1 (likely >1).
        # We clamp to [0, 1] to ensure valid probability range.
        x_min[:, cat_indices] = torch.clamp(x_min[:, cat_indices], 0.0, 1.0)
        x_max[:, cat_indices] = torch.clamp(x_max[:, cat_indices], 0.0, 1.0)
    
    best_adv = x_expanded.clone()
    best_loss = torch.zeros(num_neighborhoods * batch_size, device=device) - float('inf')
    
    for restart in range(num_restarts):
        # Random initialization
        x_adv = x_expanded.clone().detach()
        
        # Random perturbation within bounds
        # Uniform noise for all features
        noise = torch.rand_like(x_adv) * (x_max - x_min) + x_min
        x_adv = noise
        
        # Ensure categoricals sum to 1 (projection) - actually we just need them in [0,1] for now
        # But let's follow the simple PGD logic of random initialization
        
        # Refined initialization:
        # Continuous: Uniform[x-eps, x+eps]
        if len(continuous_features) > 0:
            # We can use the x_min/x_max we calculated
            pass # Already done by the uniform noise above
            
        # Categorical: Random simplex if free?
        # The simple PGD initializes categoricals by random [0,1] normalized.
        # Here we should respect the "fixed" ones.
        # If eps=0, x_min=x_max=x, so noise is x. Correct.
        # If eps=1, x_min=0, x_max=1, so noise is random [0,1]. Correct.
        
        # Normalize categoricals to sum to 1?
        # The simple PGD does: random_vals / sum.
        # We should probably do that for the "free" categoricals.
        # But it's hard to vectorize "free" vs "fixed" groups if they differ per neighborhood/sample.
        # For now, let's just clip to [0,1] and let the optimizer handle it.
        # Or we can re-normalize.
        
        for group in categorical_features:
             # We want to normalize only if the group is "free".
             # A group is free if epsilon is 1 for its features.
             # We can check one feature in the group.
             # eps_expanded[:, group[0]] will be 1.0 or 0.0.
             
             # Actually, simpler: just normalize everything. 
             # If fixed, it will be fixed to 1-hot (or whatever x was), sum is 1.
             # If free, it will be random [0,1], sum needs normalization.
             
             # However, if we normalize "fixed" values which are 0 or 1, they stay 0 or 1.
             # So normalizing is safe.
             group_vals = x_adv[:, group]
             group_vals = group_vals / (group_vals.sum(dim=1, keepdim=True) + 1e-8)
             x_adv[:, group] = group_vals

        # PGD iterations
        for step in range(num_steps):
            x_adv.requires_grad_(True)
            
            # Forward pass
            outputs = model(x_adv)
            loss = F.cross_entropy(outputs, y_expanded, reduction='sum')
            
            # Backward pass
            model.zero_grad()
            loss.backward()
            
            with torch.no_grad():
                grad_sign = x_adv.grad.sign()
                x_adv = x_adv + step_size * grad_sign
                
                # Projection
                x_adv = torch.max(torch.min(x_adv, x_max), x_min)
                
                # Normalize categoricals?
                # Simple PGD doesn't normalize during steps, just clamps to [0,1].
                # We already clamped via x_min/x_max (which are in [0,1] for cats).
                
                x_adv = x_adv.detach()
        
        # Evaluate final loss
        with torch.no_grad():
            final_outputs = model(x_adv)
            final_loss = F.cross_entropy(final_outputs, y_expanded, reduction='none')
            
            update_mask = final_loss > best_loss
            best_adv[update_mask] = x_adv[update_mask]
            best_loss[update_mask] = final_loss[update_mask]

    # Post-process: Argmax for categoricals
    with torch.no_grad():
        for group in categorical_features:
            group_vals = best_adv[:, group]
            if use_soft_argmax:
                # Soft argmax: sample from softmax probabilities
                probs = F.softmax(group_vals, dim=1)
                sampled_idx = torch.multinomial(probs, num_samples=1).squeeze(1)
                # Create one-hot encoding from sampled indices
                one_hot = F.one_hot(sampled_idx, num_classes=len(group)).float()
                best_adv[:, group] = one_hot
            else:
                # Hard argmax: use one-hot encoding
                max_idx = group_vals.argmax(dim=1)
                one_hot = F.one_hot(max_idx, num_classes=len(group)).float()
                best_adv[:, group] = one_hot

    # Reshape back to [N, B, D]
    return best_adv.view(num_neighborhoods, batch_size, num_features)
