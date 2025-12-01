from project_code.pgd_attack import TRAIN_K, EVAL_K, TRAIN_RESTARTS, EVAL_RESTARTS
import argparse
import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from project_code.utils.task_parsing import parse_testcase, Task4
from project_code.networks import get_network
from project_code.pgd_attack import pgd_attack_flexible
from project_code.adversarial_training import construct_input_boxes
from project_code.utils.formula_parsing import parse
from tqdm import tqdm

DEVICE = 'cpu'

# Constants for PGD attack parameter search
# Step sizes are adaptive: actual_step_size = step_size / attack_steps
# For EVAL_K=60: these give actual steps of [0.008, 0.017, 0.033, 0.050, 0.083, 0.167]
# For TRAIN_K=10: these give actual steps of [0.050, 0.100, 0.200, 0.300, 0.500, 1.000]
STEP_SIZES_TO_TRY = [0.1, 0.2, 0.5]
ATTACK_STEPS_TO_TRY = [EVAL_K, TRAIN_K]

def load_data(dataset_path: str):
    """Load dataset."""
    data = np.load(dataset_path)
    X, y = data["X"], data["y"]
    
    # Convert to tensors
    X = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    y = torch.tensor(y, dtype=torch.long, device=DEVICE)
    
    return X, y

def create_base_model(spec: Task4):
    """Create encoder + classifier model from weights."""
    # Load encoder from weights
    encoder = get_network(
        spec.input.encoder_descriptor,
        in_dim=spec.input.total_num_features,
        num_class=50,
        weight_path=spec.input.weights_path if hasattr(spec.input, 'weights_path') else "",
        device=DEVICE,
        train=False
    )
    
    latent_dim = int(spec.input.encoder_descriptor.split("_")[-1])
    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=latent_dim,
        num_class=2,
        weight_path=spec.classifier.weight_path,
        device=DEVICE
    )
    
    model = nn.Sequential(encoder, classifier).to(DEVICE)
    model.eval()
    return model

def compute_clean_accuracy(model, X, y, batch_size=64):
    """Compute clean accuracy."""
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

def compute_adversarial_accuracy_with_param_search(model, X, y, continuous_features, categorical_features,
                                                     epsilons, use_soft_argmax=False, attack_restarts=EVAL_RESTARTS, 
                                                     batch_size=64, step_sizes_to_try=None, 
                                                     attack_steps_to_try=None):
    """Compute adversarial accuracy with step_size and attack_steps search."""
    if step_sizes_to_try is None:
        step_sizes_to_try = STEP_SIZES_TO_TRY
    if attack_steps_to_try is None:
        attack_steps_to_try = ATTACK_STEPS_TO_TRY
    
    best_step_size = None
    best_attack_steps = None
    best_adv_acc = 1.0  # Start with worst case for defender
    param_results = {}
    
    total_combinations = len(step_sizes_to_try) * len(attack_steps_to_try)
    print(f"\n  Searching over {len(step_sizes_to_try)} step sizes × {len(attack_steps_to_try)} attack steps = {total_combinations} combinations...")
    
    for attack_steps in attack_steps_to_try:
        for step_size in step_sizes_to_try:
            dataset = TensorDataset(X, y)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
            
            total_adv_correct = 0
            total = 0
            
            step_size_str = "auto" if step_size is None else f"{step_size:.3f}"
            param_key = f"steps={attack_steps},size={step_size_str}"
            
            for X_batch, y_batch in tqdm(loader, desc=f"  {param_key}", leave=False):
                # Adversarial accuracy
                X_adv_all = pgd_attack_flexible(
                    model, X_batch, y_batch, continuous_features, categorical_features,
                    epsilons, attack_steps, step_size= step_size / attack_steps, num_restarts=attack_restarts, 
                    device=DEVICE, use_soft_argmax=use_soft_argmax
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
            
            adv_acc = total_adv_correct / total
            param_results[param_key] = {
                "attack_steps": attack_steps,
                "step_size": step_size,
                "adv_acc": adv_acc
            }
            
            print(f"    {param_key}: Adv Acc = {adv_acc:.2%}")
            
            # Lower adversarial accuracy = stronger attack (better for finding worst case)
            if adv_acc < best_adv_acc:
                best_adv_acc = adv_acc
                best_step_size = step_size
                best_attack_steps = attack_steps
    
    best_step_size_str = "auto" if best_step_size is None else f"{best_step_size:.3f}"
    print(f"  ✓ Best params: steps={best_attack_steps}, size={best_step_size_str} (Adv Acc = {best_adv_acc:.2%})")
    
    return best_adv_acc, best_attack_steps, best_step_size, param_results


def compute_neighborhood_complexity(epsilons, continuous_features, categorical_features):
    """Compute complexity metrics for the neighborhood definition."""
    metrics = {}
    
    # Number of neighborhoods
    num_neighborhoods = epsilons.size(0)
    metrics["num_neighborhoods"] = num_neighborhoods
    
    # For each neighborhood, compute metrics
    all_l1_norms = []
    all_l2_norms = []
    all_free_cat_counts = []
    
    for neighborhood_idx in range(num_neighborhoods):
        eps = epsilons[neighborhood_idx]
        
        # Continuous feature norms
        if len(continuous_features) > 0:
            cont_eps = eps[continuous_features]
            l1_norm = cont_eps.abs().sum().item()
            l2_norm = cont_eps.pow(2).sum().sqrt().item()
            
            # Normalize by number of continuous features
            l1_norm_normalized = l1_norm / len(continuous_features)
            l2_norm_normalized = l2_norm / np.sqrt(len(continuous_features))
            
            all_l1_norms.append(l1_norm_normalized)
            all_l2_norms.append(l2_norm_normalized)
        
        # Count free categorical features (epsilon = 1.0)
        cat_indices = []
        for group in categorical_features:
            cat_indices.extend(group)
        
        if len(cat_indices) > 0:
            cat_eps = eps[cat_indices]
            # A categorical feature group is "free" if any of its features has eps = 1.0
            num_free_cat_features = 0
            for group in categorical_features:
                group_eps = eps[group]
                if (group_eps == 1.0).any():
                    num_free_cat_features += 1
            
            all_free_cat_counts.append(num_free_cat_features)
    
    # Average metrics across neighborhoods
    if all_l1_norms:
        metrics["avg_l1_norm_continuous"] = np.mean(all_l1_norms)
        metrics["avg_l2_norm_continuous"] = np.mean(all_l2_norms)
    else:
        metrics["avg_l1_norm_continuous"] = 0.0
        metrics["avg_l2_norm_continuous"] = 0.0
    
    if all_free_cat_counts:
        metrics["avg_num_free_categorical_groups"] = np.mean(all_free_cat_counts)
        metrics["total_categorical_groups"] = len(categorical_features)
    else:
        metrics["avg_num_free_categorical_groups"] = 0.0
        metrics["total_categorical_groups"] = 0
    
    return metrics

def main():
    parser = argparse.ArgumentParser(description="Benchmark base models on all test cases")
    parser.add_argument("--test_cases_dir", type=str, default="test_cases/task4",
                       help="Directory containing task4 test cases")
    parser.add_argument("--attack_steps", type=int, default=40,
                       help="PGD steps for adversarial evaluation")
    parser.add_argument("--attack_restarts", type=int, default=EVAL_RESTARTS,
                       help="PGD restarts for adversarial evaluation")
    parser.add_argument("--output", type=str, default="benchmark_results.json",
                       help="Output file for results")
    args = parser.parse_args()
    
    # Find all task4 test cases
    test_cases_path = Path(args.test_cases_dir)
    test_cases = sorted(test_cases_path.glob("task4_*.toml"))
    
    print(f"Found {len(test_cases)} test cases")
    
    results = []
    
    for test_case in test_cases:
        print(f"\n{'='*60}")
        print(f"Benchmarking {test_case.name}")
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
        
        # Create base model
        print("Loading base model from weights...")
        model = create_base_model(spec)
        
        # Compute clean accuracy
        print("Computing clean accuracy...")
        clean_acc = compute_clean_accuracy(model, X, y)
        print(f"Clean accuracy: {clean_acc:.2%}")
        
        # Compute adversarial accuracy with hard argmax (search for best params)
        print("Computing adversarial accuracy (hard argmax) with parameter search...")
        adv_acc_hard, best_steps_hard, best_stepsize_hard, param_results_hard = compute_adversarial_accuracy_with_param_search(
            model, X, y,
            spec.input.continuous_features, spec.input.categorical_features,
            epsilons, use_soft_argmax=False, attack_restarts=args.attack_restarts
        )
        print(f"Adversarial accuracy (hard): {adv_acc_hard:.2%} (steps={best_steps_hard}, size={best_stepsize_hard})")
        
        # Compute adversarial accuracy with soft argmax (search for best params)
        print("Computing adversarial accuracy (soft argmax) with parameter search...")
        adv_acc_soft, best_steps_soft, best_stepsize_soft, param_results_soft = compute_adversarial_accuracy_with_param_search(
            model, X, y,
            spec.input.continuous_features, spec.input.categorical_features,
            epsilons, use_soft_argmax=True, attack_restarts=args.attack_restarts
        )
        print(f"Adversarial accuracy (soft): {adv_acc_soft:.2%} (steps={best_steps_soft}, size={best_stepsize_soft})")
        
        # Compute neighborhood complexity
        print("Computing neighborhood complexity metrics...")
        complexity_metrics = compute_neighborhood_complexity(
            epsilons, spec.input.continuous_features, spec.input.categorical_features
        )
        
        # Get target accuracies
        target_clean = spec.general_info.target_accuracy_clean
        target_adv = spec.general_info.target_accuracy_adv
        base_clean = spec.general_info.base_accuracy_clean
        base_adv = spec.general_info.base_accuracy_adv
        
        # Store results
        result_entry = {
            "test_case": test_case.name,
            "clean_accuracy": clean_acc,
            "adversarial_accuracy_hard_argmax": adv_acc_hard,
            "adversarial_accuracy_soft_argmax": adv_acc_soft,
            "best_attack_steps_hard": best_steps_hard,
            "best_step_size_hard": best_stepsize_hard,
            "best_attack_steps_soft": best_steps_soft,
            "best_step_size_soft": best_stepsize_soft,
            "param_results_hard": param_results_hard,
            "param_results_soft": param_results_soft,
            "target_clean_accuracy": target_clean,
            "target_adversarial_accuracy": target_adv,
            "base_clean_accuracy": base_clean,
            "base_adversarial_accuracy": base_adv,
            **complexity_metrics
        }
        
        results.append(result_entry)
        
        # Save after each test case
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults:")
        print(f"  Clean:           {clean_acc:.2%}")
        print(f"  Adv Hard:        {adv_acc_hard:.2%} (steps={best_steps_hard}, size={best_stepsize_hard})")
        print(f"  Adv Soft:        {adv_acc_soft:.2%} (steps={best_steps_soft}, size={best_stepsize_soft})")
        print(f"  Neighborhoods:   {complexity_metrics['num_neighborhoods']}")
    
    print(f"\n{'='*60}")
    print(f"Results saved to {args.output}")
    print('='*60)
    
    # Print summary table
    print("\nSUMMARY:")
    print(f"{'Test Case':<20} {'Clean':<10} {'Adv Hard':<10} {'Adv Soft':<10} {'Steps H':<8} {'Size H':<8} {'Steps S':<8} {'Size S':<8}")
    print("-" * 100)
    for r in results:
        size_h = "auto" if r['best_step_size_hard'] is None else f"{r['best_step_size_hard']:.3f}"
        size_s = "auto" if r['best_step_size_soft'] is None else f"{r['best_step_size_soft']:.3f}"
        print(f"{r['test_case']:<20} {r['clean_accuracy']:>8.2%} {r['adversarial_accuracy_hard_argmax']:>9.2%} "
              f"{r['adversarial_accuracy_soft_argmax']:>9.2%} {r['best_attack_steps_hard']:>7} {size_h:>7} "
              f"{r['best_attack_steps_soft']:>7} {size_s:>7}")

if __name__ == "__main__":
    main()
