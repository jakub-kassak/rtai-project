import argparse
import math
import torch
import torch.nn as nn
import numpy as np
import random
import os
import json
from pathlib import Path
from sklearn.model_selection import KFold
from torch.utils.data import TensorDataset, DataLoader, Subset
from project_code.utils.task_parsing import parse_testcase, Task4
from project_code.networks import get_network
from project_code.pgd_attack import pgd_attack_flexible
from project_code.adversarial_training import construct_input_boxes
from project_code.utils.formula_parsing import parse
from tqdm import tqdm
import itertools
from multiprocessing import Pool, cpu_count
import functools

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
g = torch.Generator()
g.manual_seed(42)

DEVICE = 'cpu'

def load_data(dataset_path: str):
    """Load dataset without splitting."""
    data = np.load(dataset_path)
    X, y = data["X"], data["y"]
    
    # Convert to tensors
    X = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    y = torch.tensor(y, dtype=torch.long, device=DEVICE)
    
    return X, y

def create_model(spec: Task4, reinitialize=False):
    """Create encoder + classifier model."""
    encoder = get_network(
        spec.input.encoder_descriptor,
        in_dim=spec.input.total_num_features,
        num_class=50,
        weight_path="",
        device=DEVICE,
        train=True
    )
    
    if reinitialize:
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
        device=DEVICE
    )
    
    model = nn.Sequential(encoder, classifier).to(DEVICE)
    return model, encoder, classifier

def train_adversarial_simple(encoder, classifier, train_loader, val_loader, continuous_features, 
                              categorical_features, epsilons, num_epochs=15, lr=0.01, lam=1.0,
                              attack_steps=10, target_clean_acc=None, target_adv_acc=None):
    """Simplified adversarial training for hyperparameter tuning."""
    model = nn.Sequential(encoder, classifier).to(DEVICE)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    current_lam = lam
    
    for epoch in range(num_epochs):
        model.train()
        
        for X_batch, y_batch in train_loader:
            # Generate adversarial examples
            model.eval()
            X_adv_all = pgd_attack_flexible(
                model, X_batch, y_batch, continuous_features, categorical_features,
                epsilons, attack_steps, num_restarts=1, device=DEVICE
            )
            model.train()
            
            num_neighborhoods = X_adv_all.size(0)
            batch_size_curr = X_batch.size(0)
            
            # Combined training
            optimizer.zero_grad()
            
            # Clean loss
            out_clean = model(X_batch)
            loss_clean = criterion(out_clean, y_batch).mean()
            
            # Adversarial loss
            X_adv_flat = X_adv_all.view(-1, X_batch.size(1))
            y_adv_flat = y_batch.repeat(num_neighborhoods)
            
            out_adv_flat = model(X_adv_flat)
            loss_adv_flat = criterion(out_adv_flat, y_adv_flat)
            
            loss_adv_reshaped = loss_adv_flat.view(num_neighborhoods, batch_size_curr)
            loss_adv_worst = loss_adv_reshaped.mean(dim=0)
            loss_adv = loss_adv_worst.mean()
            
            loss = loss_clean + current_lam * loss_adv
            loss.backward()
            optimizer.step()
    
    model.eval()
    return encoder

def evaluate_model_kfold(model, val_loader, continuous_features, categorical_features,
                         epsilons, attack_steps=40, attack_restarts=3):
    """Evaluate model on validation set."""
    model.eval()
    
    total_clean_correct, total_adv_correct, total = 0, 0, 0
    
    for X_batch, y_batch in val_loader:
        # Clean accuracy
        with torch.no_grad():
            out_clean = model(X_batch)
            total_clean_correct += (out_clean.argmax(dim=1) == y_batch).sum().item()
        
        # Adversarial accuracy
        X_adv_all = pgd_attack_flexible(
            model, X_batch, y_batch, continuous_features, categorical_features,
            epsilons, attack_steps, num_restarts=attack_restarts, device=DEVICE
        )
        
        num_neighborhoods = X_adv_all.size(0)
        batch_size_curr = X_batch.size(0)
        
        with torch.no_grad():
            X_adv_flat = X_adv_all.view(-1, X_batch.size(1))
            out_adv_flat = model(X_adv_flat)
            
            out_adv_reshaped = out_adv_flat.argmax(dim=1).view(num_neighborhoods, batch_size_curr)
            y_batch_expanded = y_batch.unsqueeze(0).expand(num_neighborhoods, -1)
            
            correct_matrix = (out_adv_reshaped == y_batch_expanded)
            robust_correct = correct_matrix.all(dim=0).sum().item()
            
            total_adv_correct += robust_correct
        
        total += X_batch.size(0)
    
    clean_acc = total_clean_correct / total
    adv_acc = total_adv_correct / total
    return clean_acc, adv_acc

def kfold_cross_validate(spec, X, y, epsilons, lr, lam, k_folds=3, num_epochs=10):
    """Perform K-fold cross validation for given hyperparameters."""
    # Re-seed for each worker to ensure reproducibility
    seed_everything(42)
    
    kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    
    clean_accs = []
    adv_accs = []
    
    dataset = TensorDataset(X, y)
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        # Create data loaders
        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)
        
        train_loader = DataLoader(
            train_subset, batch_size=64, shuffle=True,
            worker_init_fn=seed_worker, generator=g
        )
        val_loader = DataLoader(
            val_subset, batch_size=64, shuffle=False,
            worker_init_fn=seed_worker, generator=g
        )
        
        # Create fresh model
        model, encoder, classifier = create_model(spec)
        
        # Train
        encoder = train_adversarial_simple(
            encoder, classifier, train_loader, val_loader,
            spec.input.continuous_features, spec.input.categorical_features,
            epsilons, num_epochs=num_epochs, lr=lr, lam=lam
        )
        
        model = nn.Sequential(encoder, classifier).to(DEVICE)
        
        # Evaluate
        clean_acc, adv_acc = evaluate_model_kfold(
            model, val_loader, 
            spec.input.continuous_features, spec.input.categorical_features,
            epsilons, attack_steps=20, attack_restarts=1
        )
        
        clean_accs.append(clean_acc)
        adv_accs.append(adv_acc)
    
    return np.mean(clean_accs), np.mean(adv_accs), np.std(clean_accs), np.std(adv_accs)

def evaluate_single_hyperparam(params):
    """Worker function to evaluate a single hyperparameter combination."""
    spec, X, y, epsilons, lr, lam, k_folds, num_epochs, target_clean, target_adv, test_case_name = params
    
    clean_mean, adv_mean, clean_std, adv_std = kfold_cross_validate(
        spec, X, y, epsilons, lr, lam, 
        k_folds=k_folds, num_epochs=num_epochs
    )
    
    # Score based on achieving targets
    clean_score = clean_mean - max(0, target_clean - clean_mean) * 2
    adv_score = adv_mean - max(0, target_adv - adv_mean) * 2
    total_score = math.sqrt(clean_score**2 + 2 * adv_score**2)
    
    result_entry = {
        "test_case": test_case_name,
        "lr": lr,
        "lam": lam,
        "clean_acc_mean": clean_mean,
        "clean_acc_std": clean_std,
        "adv_acc_mean": adv_mean,
        "adv_acc_std": adv_std,
        "score": total_score,
        "target_clean": target_clean,
        "target_adv": target_adv
    }
    
    return result_entry, lr, lam, clean_mean, clean_std, adv_mean, adv_std, total_score

def main():
    seed_everything(42)
    
    parser = argparse.ArgumentParser(description="Hyperparameter tuning with K-fold CV")
    parser.add_argument("--test_cases_dir", type=str, default="test_cases/task4",
                       help="Directory containing task4 test cases")
    parser.add_argument("--k_folds", type=int, default=3,
                       help="Number of folds for cross validation")
    parser.add_argument("--num_epochs", type=int, default=10,
                       help="Training epochs per fold")
    parser.add_argument("--num_workers", type=int, default=min(cpu_count() - 1, 4),
                       help="Number of parallel workers (default: min(cpu_count-1, 4))")
    parser.add_argument("--output", type=str, default="hyperparameter_results.json",
                       help="Output file for results")
    args = parser.parse_args()
    
    print(f"Using {args.num_workers} parallel workers")
    
    # Find all task4 test cases
    test_cases_path = Path(args.test_cases_dir)
    test_cases = sorted(test_cases_path.glob("task4_*.toml"))
    
    print(f"Found {len(test_cases)} test cases")
    
    # Define hyperparameter grid
    lr_values = [0.001, 0.005, 0.01, 0.02]
    lam_values = [0.5, 1.0, 2.0, 4.0]
    
    results = []
    
    for test_case in test_cases:
        print(f"\n{'='*60}")
        print(f"Processing {test_case.name}")
        print('='*60)
        
        # Load spec
        spec = parse_testcase(str(test_case))
        if not isinstance(spec, Task4):
            print(f"Skipping {test_case.name} - not a Task4 spec")
            continue
        
        # Parse formula and construct epsilons
        formula = parse(spec.general_info.formula)
        n_features = len(spec.input.continuous_features) + sum(
            len(group) for group in spec.input.categorical_features
        )
        input_x = torch.zeros(n_features, device=DEVICE)
        input_boxes = construct_input_boxes(
            formula, spec.input.continuous_features, 
            spec.input.categorical_features, input_x, n_features
        )
        epsilons = torch.stack([box.ub for box in input_boxes]).to(DEVICE)
        
        # Load data
        X, y = load_data(spec.input.dataset_path)
        
        # Get targets
        target_clean = spec.general_info.target_accuracy_clean
        target_adv = spec.general_info.target_accuracy_adv
        
        print(f"Target Clean: {target_clean:.2%}, Target Adv: {target_adv:.2%}")
        
        best_score = -float('inf')
        best_params = None
        
        # Prepare parameters for parallel processing
        hyperparam_combinations = list(itertools.product(lr_values, lam_values))
        param_list = [
            (spec, X, y, epsilons, lr, lam, args.k_folds, args.num_epochs, 
             target_clean, target_adv, test_case.name)
            for lr, lam in hyperparam_combinations
        ]
        
        # Parallel grid search
        print(f"Evaluating {len(param_list)} hyperparameter combinations in parallel...")
        with Pool(processes=args.num_workers) as pool:
            pool_results = list(tqdm(
                pool.imap(evaluate_single_hyperparam, param_list),
                total=len(param_list),
                desc="Hyperparameter search"
            ))
        
        # Process results
        for result_entry, lr, lam, clean_mean, clean_std, adv_mean, adv_std, total_score in pool_results:
            print(f"\nlr={lr}, lam={lam}")
            print(f"  Clean: {clean_mean:.2%} (±{clean_std:.2%})")
            print(f"  Adv:   {adv_mean:.2%} (±{adv_std:.2%})")
            print(f"  Score: {total_score:.4f}")
            
            results.append(result_entry)
            
            if total_score > best_score:
                best_score = total_score
                best_params = {"lr": lr, "lam": lam}
        
        print(f"\nBest params for {test_case.name}: {best_params}")
        print(f"Best score: {best_score:.4f}")
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Results saved to {args.output}")
    print('='*60)
    
    # Print summary
    print("\nSUMMARY BY TEST CASE:")
    test_case_names = sorted(set(r["test_case"] for r in results))
    for tc_name in test_case_names:
        tc_results = [r for r in results if r["test_case"] == tc_name]
        best = max(tc_results, key=lambda x: x["score"])
        print(f"\n{tc_name}:")
        print(f"  Best: lr={best['lr']}, lam={best['lam']}")
        print(f"  Clean: {best['clean_acc_mean']:.2%} (target: {best['target_clean']:.2%})")
        print(f"  Adv:   {best['adv_acc_mean']:.2%} (target: {best['target_adv']:.2%})")

if __name__ == "__main__":
    main()
