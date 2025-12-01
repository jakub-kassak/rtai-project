import argparse
import math
import torch
import torch.nn as nn
import json
import numpy as np
from pathlib import Path
from sklearn.model_selection import KFold
from torch.utils.data import Subset
from project_code.utils.task_parsing import parse_testcase, Task4
from project_code.adversarial_training import construct_input_boxes
from project_code.utils.formula_parsing import parse
from tqdm import tqdm
import itertools
from multiprocessing import Pool, cpu_count
from project_code.utils.training_utils import (
    seed_everything, load_data, load_and_split_data, create_model,
    train_adversarial, evaluate_model
)
from project_code.pgd_attack import EVAL_K, TRAIN_K, EVAL_RESTARTS, TRAIN_RESTARTS

DEVICE = 'cpu'


from torch.utils.data import TensorDataset, DataLoader

def kfold_cross_validate(spec, X, y, epsilons, lr, lam, use_soft_argmax, max_epochs=30, 
                         eval_interval=5, k_folds=3):
    """Perform K-fold cross validation with epoch checkpoints."""
    seed_everything(42)
    
    kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    
    # Store results for each epoch checkpoint
    epoch_results = {epoch: {'clean': [], 'adv': []} 
                     for epoch in range(eval_interval, max_epochs + 1, eval_interval)}
    
    dataset = TensorDataset(X, y)
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)
        
        from project_code.utils.training_utils import get_generator, seed_worker
        g = get_generator()
        train_loader = DataLoader(
            train_subset, batch_size=64, shuffle=True,
            worker_init_fn=seed_worker, generator=g
        )
        val_loader = DataLoader(
            val_subset, batch_size=64, shuffle=False,
            worker_init_fn=seed_worker, generator=g
        )
        
        # Create fresh model
        model, encoder, classifier = create_model(spec, initialize_encoder=True, device=DEVICE)
        
        # Train with checkpoints at intervals
        for current_epoch in range(eval_interval, max_epochs + 1, eval_interval):
            # Train for eval_interval epochs
            epochs_to_train = eval_interval if current_epoch > eval_interval else current_epoch
            
            encoder = train_adversarial(
                encoder, classifier,
                train_subset.dataset.tensors[0][train_idx],
                train_subset.dataset.tensors[1][train_idx],
                spec.input.continuous_features, spec.input.categorical_features,
                epsilons, num_epochs=epochs_to_train, lr=lr, lam=lam,
                attack_steps=TRAIN_K, use_soft_argmax=use_soft_argmax,
                device=DEVICE, verbose=False
            )
            
            model = nn.Sequential(encoder, classifier).to(DEVICE)
            
            # Evaluate at this checkpoint (always with hard argmax)
            clean_acc, adv_acc = evaluate_model(
                model,
                val_subset.dataset.tensors[0][val_idx],
                val_subset.dataset.tensors[1][val_idx],
                spec.input.continuous_features, spec.input.categorical_features,
                epsilons, attack_steps=EVAL_K, attack_restarts=TRAIN_RESTARTS,
                use_soft_argmax=False,  # Always evaluate with hard argmax
                device=DEVICE
            )
            
            epoch_results[current_epoch]['clean'].append(clean_acc)
            epoch_results[current_epoch]['adv'].append(adv_acc)
    
    # Aggregate results across folds for each epoch
    aggregated_results = {}
    for epoch in epoch_results:
        clean_accs = epoch_results[epoch]['clean']
        adv_accs = epoch_results[epoch]['adv']
        aggregated_results[epoch] = {
            'clean_mean': np.mean(clean_accs),
            'clean_std': np.std(clean_accs),
            'adv_mean': np.mean(adv_accs),
            'adv_std': np.std(adv_accs)
        }
    
    return aggregated_results

def evaluate_single_hyperparam(params):
    """Worker function to evaluate a single hyperparameter combination."""
    spec, X, y, epsilons, lr, lam, use_soft_argmax, max_epochs, eval_interval, k_folds, target_clean, target_adv, test_case_name = params
    
    epoch_results = kfold_cross_validate(
        spec, X, y, epsilons, lr, lam, use_soft_argmax,
        max_epochs=max_epochs, eval_interval=eval_interval, k_folds=k_folds
    )
    
    # Find best epoch based on score
    best_epoch = None
    best_score = -float('inf')
    best_result = None
    
    for epoch, metrics in epoch_results.items():
        clean_mean = metrics['clean_mean']
        adv_mean = metrics['adv_mean']
        clean_std = metrics['clean_std']
        adv_std = metrics['adv_std']
        
        # Score based on achieving targets
        clean_score = clean_mean - max(0, target_clean - clean_mean)
        adv_score = adv_mean - max(0, target_adv - adv_mean) * 2
        if clean_score < 0 or adv_score < 0:
            total_score = min(clean_score, 0) + min(adv_score, 0)
        else:
            total_score = math.sqrt(clean_score * adv_score)
        
        if total_score > best_score:
            best_score = total_score
            best_epoch = epoch
            best_result = {
                "test_case": test_case_name,
                "lr": lr,
                "lam": lam,
                "use_soft_argmax": use_soft_argmax,
                "best_num_epochs": epoch,
                "clean_acc_mean": clean_mean,
                "clean_acc_std": clean_std,
                "adv_acc_mean": adv_mean,
                "adv_acc_std": adv_std,
                "score": total_score,
                "target_clean": target_clean,
                "target_adv": target_adv,
                "epoch_results": epoch_results  # Store all epoch results
            }
    
    return (best_result, lr, lam, use_soft_argmax, best_epoch,
            best_result['clean_acc_mean'], best_result['clean_acc_std'],
            best_result['adv_acc_mean'], best_result['adv_acc_std'], best_score)


def main():
    seed_everything(42)
    
    parser = argparse.ArgumentParser(description="Hyperparameter tuning with K-fold CV")
    parser.add_argument("--test_cases_dir", type=str, default="test_cases/task4",
                       help="Directory containing task4 test cases")
    parser.add_argument("--k_folds", type=int, default=3,
                       help="Number of folds for cross validation")
    parser.add_argument("--max_epochs", type=int, default=30,
                       help="Maximum training epochs")
    parser.add_argument("--eval_interval", type=int, default=5,
                       help="Evaluate every N epochs")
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
    soft_argmax_values = [False, True]  # Try both hard and soft argmax
    
    results = []
    processed_test_cases = set()

    # Load existing results if file exists for resuming and skipping
    if Path(args.output).exists():
        with open(args.output, 'r') as f:
            try:
                existing_results = json.load(f)
                results.extend(existing_results)
                processed_test_cases = {r["test_case"] for r in existing_results}
                print(f"Loaded {len(existing_results)} existing results from {args.output}. Already processed test cases: {processed_test_cases}")
            except json.JSONDecodeError:
                print(f"Warning: Could not decode existing results from {args.output}. Starting fresh.")
                results = []
                processed_test_cases = set()

    for test_case in test_cases:
        if test_case.name in processed_test_cases:
            print(f"\n{'='*60}")
            print(f"Skipping {test_case.name} - already processed.")
            print('='*60)
            continue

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
        hyperparam_combinations = list(itertools.product(lr_values, lam_values, soft_argmax_values))
        param_list = [
            (spec, X, y, epsilons, lr, lam, use_soft, args.max_epochs, args.eval_interval,
             args.k_folds, target_clean, target_adv, test_case.name)
            for lr, lam, use_soft in hyperparam_combinations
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
        for result_entry, lr, lam, use_soft, best_epoch, clean_mean, clean_std, adv_mean, adv_std, total_score in pool_results:
            print(f"\nlr={lr}, lam={lam}, soft_argmax={use_soft}, best_epochs={best_epoch}")
            print(f"  Clean: {clean_mean:.2%} (±{clean_std:.2%})")
            print(f"  Adv:   {adv_mean:.2%} (±{adv_std:.2%})")
            print(f"  Score: {total_score:.4f}")
            
            results.append(result_entry)
            
            if total_score > best_score:
                best_score = total_score
                best_params = result_entry # Store the full result_entry
        
        print(f"\nBest params for {test_case.name}:")
        print(f"  lr={best_params['lr']}, lam={best_params['lam']}, "  
              f"soft_argmax={best_params['use_soft_argmax']}, epochs={best_params['best_num_epochs']}")
        print(f"Best score: {best_score:.4f}")
        with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
        
        # --- Final Verification with Specific Step Sizes ---
        if best_params is not None:
            print(f"\n--- Final Verification for {test_case.name} ---")
            print("Training new model with best params and step_size=0.25...")
            
            # Load and split data for final verification
            X_train, X_val, y_train, y_val = load_and_split_data(spec.input.dataset_path, device=DEVICE)
            
            # Create model
            model_final, encoder_final, classifier_final = create_model(spec, device=DEVICE)
            
            # Train with step_size=0.25
            encoder_final = train_adversarial(
                encoder_final, classifier_final, X_train, y_train,
                spec.input.continuous_features, spec.input.categorical_features,
                epsilons, num_epochs=best_params['best_num_epochs'], 
                lr=best_params['lr'], lam=best_params['lam'],
                attack_steps=TRAIN_K, step_size=0.25, 
                use_soft_argmax=best_params['use_soft_argmax'],
                device=DEVICE, verbose=True
            )
            model_final = nn.Sequential(encoder_final, classifier_final).to(DEVICE)
            
            # Evaluate with step_size=0.25
            print("\nEvaluating with step_size=0.25...")
            clean_acc_025, adv_acc_025 = evaluate_model(
                model_final, X_val, y_val,
                spec.input.continuous_features, spec.input.categorical_features,
                epsilons, attack_steps=EVAL_K, step_size=0.25, 
                attack_restarts=EVAL_RESTARTS, use_soft_argmax=False,
                device=DEVICE
            )
            print(f"  Clean: {clean_acc_025:.2%}")
            print(f"  Adv (0.25): {adv_acc_025:.2%}")
            
            # Evaluate with step_size=3.0
            print("\nEvaluating with step_size=3.0...")
            _, adv_acc_300 = evaluate_model(
                model_final, X_val, y_val,
                spec.input.continuous_features, spec.input.categorical_features,
                epsilons, attack_steps=EVAL_K, step_size=3.0, 
                attack_restarts=EVAL_RESTARTS, use_soft_argmax=False,
                device=DEVICE
            )
            print(f"  Adv (3.0): {adv_acc_300:.2%}")
            
            # Add to results
            best_params['final_verification'] = {
                "step_size_0.25_clean": clean_acc_025,
                "step_size_0.25_adv": adv_acc_025,
                "step_size_3.0_adv": adv_acc_300
            }
            
            # Update results file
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
