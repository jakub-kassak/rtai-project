import random
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from project_code.box import AbstractBox
from project_code.utils.formula_parsing import And, Formula, Or
from project_code.verify_encoder import construct_input_box

torch.autograd.set_detect_anomaly(True)

# Constants
LR = 0.1
BATCH_SIZE = 64
NUM_EPOCHS = 18
TRAIN_K = 9
EVAL_K = 100
LAM = 1.4
DEVICE = "cpu"
ALPHA = 90000.  # For step size: alpha * eps / K, but adjusted
ALPHA = 5.  # For step size: alpha * eps / K, but adjusted
ALPHA_TRAIN = 5
DISABLE_OUTPUT = True


def precompute_categorical_indices(categorical_features: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Precompute indices for fast vectorized normalization of categorical groups.
    """
    flat_feat_indices = []
    group_indices = []
    for group_id, feats in enumerate(categorical_features):
        flat_feat_indices.extend(feats)
        group_indices.extend([group_id] * len(feats))
    idx_tensor = torch.tensor(
        flat_feat_indices, device=DEVICE, dtype=torch.long)
    group_tensor = torch.tensor(group_indices, device=DEVICE, dtype=torch.long)
    num_groups = len(categorical_features)
    return idx_tensor, group_tensor, num_groups


def clamp_with_categoricals(
    x: torch.Tensor,
    x_min: torch.Tensor,
    x_max: torch.Tensor,
    idx_tensor: torch.Tensor,
    group_tensor: torch.Tensor,
    num_groups: int
) -> torch.Tensor:
    """
    Clamp tensor to [x_min, x_max] and normalize categorical groups to sum to 1.
    Vectorized for efficiency.
    """
    x_new = torch.clamp(x, min=x_min, max=x_max)
    if (x != x_min).any():
        a = 1
    if num_groups == 0:
        return x_new
    # Extract categorical data
    cat_data = x_new.index_select(1, idx_tensor)
    batch_size = x.shape[0]
    expanded_groups = group_tensor.unsqueeze(0).expand(batch_size, -1)
    # Compute group sums
    sums = torch.zeros(batch_size, num_groups, device=x.device, dtype=x.dtype)
    sums.scatter_add_(1, expanded_groups, cat_data)
    # Align sums and normalize
    sums_aligned = sums.gather(1, expanded_groups)
    cat_data = cat_data / (sums_aligned + 1e-12)
    # Copy back
    x_new.index_copy_(1, idx_tensor, cat_data)
    return x_new


def recursive_or(f: Formula) -> List[Formula]:
    """Recursively flatten OR formulas into a list."""
    if isinstance(f, Or):
        return recursive_or(f.left) + recursive_or(f.right)
    return [f]


def construct_input_boxes(
    formula: Formula,
    continuous_features: List[int],
    categorical_features: List[List[int]],
    input_x: torch.Tensor,
    n_features: int
) -> List[AbstractBox]:
    """Construct abstract input boxes from the given formula."""
    assert isinstance(formula, And)
    base_box = construct_input_box(
        continuous_features, categorical_features, formula.left, input_x, n_features)
    clauses = recursive_or(formula.right)
    boxes = []
    for clause in clauses:
        box = construct_input_box(
            continuous_features, categorical_features, clause, input_x, n_features)
        intersected_box = box.intersect(base_box)
        boxes.append(intersected_box)
    return boxes


def pgd_attack(
    model: nn.Sequential,
    x_batch: torch.Tensor,
    target: torch.Tensor,
    k: int,
    eps: torch.Tensor,
    eps_step: torch.Tensor,
    idx_tensor: torch.Tensor,
    group_tensor: torch.Tensor,
    num_groups: int,
    use_categoricals: bool = True,
    num_restarts: int = 1,
    categorical_features: Optional[List] = None
) -> torch.Tensor:
    """
    Projected Gradient Descent attack with optional categorical handling and multiple restarts.
    Maximizes cross-entropy loss. If num_restarts > 1, selects the adversarial example with the highest loss per sample.
    """
    orig_batch_size = x_batch.size(0)
    if num_restarts > 1:
        # Repeat inputs for restarts
        x_batch = x_batch.repeat(num_restarts, 1)
        target = target.repeat(num_restarts)
        # Assuming eps and eps_step are [n_features], broadcast to [batch_size * num_restarts, n_features]
        if eps.dim() == 1:
            eps = eps.unsqueeze(0).expand(x_batch.size(0), -1)
        else:
            eps = eps.repeat(num_restarts, 1)
        if eps_step.dim() == 1:
            eps_step = eps_step.unsqueeze(0).expand(x_batch.size(0), -1)
        else:
            eps_step = eps_step.repeat(num_restarts, 1)
    else:
        # Ensure eps and eps_step are [batch_size, n_features] for consistency
        if eps.dim() == 1:
            eps = eps.unsqueeze(0).expand(orig_batch_size, -1)
        if eps_step.dim() == 1:
            eps_step = eps_step.unsqueeze(0).expand(orig_batch_size, -1)

    x_min = x_batch - eps
    x_max = x_batch + eps
    # Random start within the box
    x_adv = x_min + (x_max - x_min) * torch.rand_like(x_batch, device=DEVICE)
    for _ in range(k):
        x_adv.requires_grad_()
        model.zero_grad()
        out = model(x_adv)
        loss = F.cross_entropy(out, target, reduction='mean')
        try:
            loss.backward()
        except RuntimeError as e:
            print(f"[Warning] Backward pass failed during PGD attack: {e}")
            continue
        if x_adv.grad is None:
            raise RuntimeError("Gradient computation failed.")

        # Ascend gradient (attack)
        step = eps_step * x_adv.grad
        step_norm = step.abs().sum() / ((step != 0).sum() + 0.1)
        step = step / (step_norm + 1e-3)
        step_size = step.abs().sum() / ((step != 0).sum() + 0.1)
        # print(step_size)
        x_adv = x_adv + step

        # Clamp/Project
        x_adv = clamp_with_categoricals(
            x_adv, x_min, x_max, idx_tensor, group_tensor, num_groups)
        x_adv = x_adv.detach()

    # If multiple restarts, select the one with max loss per original sample
    if num_restarts > 1:
        with torch.no_grad():
            out_adv = model(x_adv)
            # Compute per-example losses (assuming target is class indices)
            losses = F.cross_entropy(out_adv, target, reduction='none')
            losses = losses.view(orig_batch_size, num_restarts)
            max_idx = losses.argmax(dim=1)
            # Gather the best (worst-case) adv examples
            x_adv = x_adv.view(orig_batch_size, num_restarts, -1)
            x_adv = x_adv[torch.arange(orig_batch_size), max_idx]

    if categorical_features:
        for feat in categorical_features:
            x_adv_feat = x_adv[..., feat]
            maxes, _ = x_adv_feat.max(dim=1, keepdim=True)
            mask = x_adv_feat == maxes
            x_adv_feat.zero_()
            x_adv_feat[mask] = 1
            x_adv[..., feat] = x_adv_feat

    return x_adv


def prepare_data(
    X: np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor
) -> Tuple[DataLoader, DataLoader]:
    """Convert data to tensors, split 80/20, create dataloaders."""
    X_tensor = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    y_tensor = torch.as_tensor(y, dtype=torch.long, device=DEVICE)
    num_samples = X_tensor.size(0)
    perm = torch.randperm(num_samples, device=DEVICE)
    split = int(0.8 * num_samples)
    train_idx, test_idx = perm[:split], perm[split:]
    train_dataset = TensorDataset(X_tensor[train_idx], y_tensor[train_idx])
    test_dataset = TensorDataset(X_tensor[test_idx], y_tensor[test_idx])
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


def evaluate_model(
    model: nn.Sequential,
    model_name: str,
    test_loader: DataLoader,
    epsilons: torch.Tensor,
    k: int,
    cat_indices: Tuple[torch.Tensor, torch.Tensor, int],
    categorical_features
) -> None:
    """Evaluate model on clean and adversarial accuracy (min over boxes)."""
    # eps2 = epsilons.clone()
    # eps2[epsilons == 0] = 0.1
    # epsilons = eps2
    model.eval()
    idx_tensor, group_tensor, num_groups = cat_indices
    tot_test, tot_acc, tot_adv_acc = 0.0, 0.0, 0.0
    for x_batch, y_batch in tqdm(test_loader, disable=DISABLE_OUTPUT):
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
        out = model(x_batch)
        pred = out.argmax(dim=1)
        acc = pred.eq(y_batch).sum().item()
        acc_adv = float('inf')
        for curr_eps in epsilons:
            eps_step = ALPHA * curr_eps / k  # Adjusted step size
            x_adv = pgd_attack(model, x_batch, y_batch, k, curr_eps,
                               eps_step, idx_tensor, group_tensor, num_groups, num_restarts=6, categorical_features=categorical_features)
            # assert ( x_adv[..., idx_tensor].count_nonzero() == num_groups ).all()
            out_adv = model(x_adv)
            pred_adv = out_adv.argmax(dim=1)
            adv_correct = pred_adv.eq(y_batch).sum().item()
            acc_adv = min(acc_adv, adv_correct)
        tot_acc += acc
        tot_adv_acc += acc_adv
        tot_test += x_batch.size(0)
    print(f"{model_name} - Real Accuracy: {tot_acc / tot_test:.5f}, Real Adv Accuracy: {tot_adv_acc / tot_test:.5f}")
    return


def init_train(
    continuous_features: List[int],
    categorical_features: List[List[int]],
    formula: Formula,
    X: np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor,
    encoder: nn.Sequential,
    classifier: nn.Sequential
):
    cat_indices = precompute_categorical_indices(categorical_features)
    n_features = len(continuous_features) + sum(len(group)
                                                for group in categorical_features)
    model = nn.Sequential(encoder, classifier).to(DEVICE)
    train_loader, test_loader = prepare_data(X, y)
    # Construct boxes using zero tensor as reference
    input_x = torch.zeros(n_features, device=DEVICE)
    input_boxes = construct_input_boxes(
        formula, continuous_features, categorical_features, input_x, n_features)
    epsilons = torch.stack([box.ub for box in input_boxes]).to(
        DEVICE)  # [n_boxes, n_features]
    # evaluate_model(model, "Base Model", test_loader,
    #                epsilons, EVAL_K, cat_indices)
    opt = torch.optim.Adam(encoder.parameters(), lr=LR, weight_decay=1e-5)
    return train_loader, test_loader, model, cat_indices, opt, epsilons


def train(
    train_loader,
    test_loader,
    model: nn.Sequential,
    cat_indices,
    opt,
    epsilons
):
    """Train encoder with adversarial training using PGD on abstract boxes."""
    # scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=15)
    idx_tensor, group_tensor, num_groups = cat_indices
    ce_loss = nn.CrossEntropyLoss()
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        total_loss_clean, total_loss_adv = 0.0, 0.0
        for x_batch, y_batch in tqdm(train_loader, disable=DISABLE_OUTPUT):
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            out_nat = model(x_batch)
            # Use hard from soft for consistency? Or keep soft.
            target = F.softmax(out_nat.detach(), dim=1).argmax(dim=1)
            model.eval()
            x_advs = []
            for curr_eps in epsilons:
                eps_step = ALPHA_TRAIN * curr_eps / TRAIN_K
                x_adv = pgd_attack(model, x_batch, target, TRAIN_K, curr_eps,
                                   eps_step, idx_tensor, group_tensor, num_groups)
                x_advs.append(x_adv)
            model.train()
            loss_nat = ce_loss(out_nat, y_batch)
            loss_adv = sum(ce_loss(model(x_adv), y_batch)
                           for x_adv in x_advs) / len(x_advs)
            loss = loss_nat + LAM * loss_adv
            total_loss_clean += loss_nat.item() * x_batch.size(0)
            total_loss_adv += loss_adv.item() * x_batch.size(0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        num_train = len(train_loader.dataset)
        if not DISABLE_OUTPUT:
            print(
                f"Epoch: {epoch}, Clean Loss: {total_loss_clean / num_train:.4f}, Adv Loss: {total_loss_adv / num_train:.4f}")
        # scheduler.step()
