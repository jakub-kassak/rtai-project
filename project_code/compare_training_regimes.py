import argparse
import torch
import torch.nn as nn
import json
from pathlib import Path
from project_code.utils.task_parsing import parse_testcase, Task4
from project_code.adversarial_training import construct_input_boxes
from project_code.utils.formula_parsing import parse
from project_code.utils.training_utils import (
    seed_everything, load_and_split_data, create_model,
    train_adversarial, evaluate_model
)
from project_code.pgd_attack import EVAL_K, TRAIN_K, EVAL_RESTARTS, TRAIN_RESTARTS

DEVICE = 'cpu'

def load_best_hyperparams(hyperparams_file):
    """Load best hyperparameters for each test case."""
    with open(hyperparams_file, 'r') as f:
        all_results = json.load(f)
    
    best_params = {}
    for test_case_name in set(r["test_case"] for r in all_results):
        tc_results = [r for r in all_results if r["test_case"] == test_case_name]
        best = max(tc_results, key=lambda x: x["score"])
        best_params[test_case_name] = {
            "lr": best["lr"],
            "lam": best["lam"]
        }
    
    return best_params

def main():
    seed_everything(42)
    
    parser = argparse.ArgumentParser(description="Compare soft vs hard argmax training")
    parser.add_argument("--test_cases_dir", type=str, default="test_cases/task4",
                       help="Directory containing task4 test cases")
    parser.add_argument("--hyperparams_file", type=str, 
                       default="hyperparameter_results_10epochs.json",
                       help="JSON file with hyperparameter tuning results")
    parser.add_argument("--num_epochs", type=int, default=15,
                       help="Training epochs")
    parser.add_argument("--attack_steps_train", type=int, default=TRAIN_K,
                       help="PGD steps during training")
    parser.add_argument("--attack_steps_eval", type=int, default=EVAL_K,
                       help="PGD steps during evaluation")
    parser.add_argument("--attack_restarts", type=int, default=EVAL_RESTARTS,
                       help="PGD restarts during evaluation")
    parser.add_argument("--output", type=str, default="training_regime_comparison.json",
                       help="Output file for results")
    args = parser.parse_args()
    
    # Load best hyperparameters
    print(f"Loading best hyperparameters from {args.hyperparams_file}")
    best_hyperparams = load_best_hyperparams(args.hyperparams_file)
    
    # Find all task4 test cases
    test_cases_path = Path(args.test_cases_dir)
    test_cases = sorted(test_cases_path.glob("task4_*.toml"))
    
    print(f"Found {len(test_cases)} test cases")
    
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
        
        # Get best hyperparameters for this test case
        if test_case.name not in best_hyperparams:
            print(f"No hyperparameters found for {test_case.name}, skipping")
            continue
        
        lr = best_hyperparams[test_case.name]["lr"]
        lam = best_hyperparams[test_case.name]["lam"]
        print(f"Using best hyperparameters: lr={lr}, lam={lam}")
        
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
        
        # Load and split data
        X_train, X_val, y_train, y_val = load_and_split_data(spec.input.dataset_path, device=DEVICE)
        print(f"Dataset split: {len(X_train)} train, {len(X_val)} validation")
        
        # TRAIN WITH HARD ARGMAX
        print("\n--- Training with HARD ARGMAX ---")
        model_hard, encoder_hard, classifier_hard = create_model(spec, device=DEVICE)
        encoder_hard = train_adversarial(
            encoder_hard, classifier_hard, X_train, y_train,
            spec.input.continuous_features, spec.input.categorical_features,
            epsilons, num_epochs=args.num_epochs, lr=lr, lam=lam,
            attack_steps=args.attack_steps_train, use_soft_argmax=False, device=DEVICE, verbose=False
        )
        model_hard = nn.Sequential(encoder_hard, classifier_hard).to(DEVICE)
        
        print("Evaluating model trained with hard argmax...")
        clean_acc_hard, adv_acc_hard = evaluate_model(
            model_hard, X_val, y_val,
            spec.input.continuous_features, spec.input.categorical_features,
            epsilons, args.attack_steps_eval, args.attack_restarts
        )
        print(f"Results (Hard): Clean={clean_acc_hard:.2%}, Adv={adv_acc_hard:.2%}")
        
        # TRAIN WITH SOFT ARGMAX
        print("\n--- Training with SOFT ARGMAX ---")
        model_soft, encoder_soft, classifier_soft = create_model(spec, device=DEVICE)
        encoder_soft = train_adversarial(
            encoder_soft, classifier_soft, X_train, y_train,
            spec.input.continuous_features, spec.input.categorical_features,
            epsilons, num_epochs=args.num_epochs, lr=lr, lam=lam,
            attack_steps=args.attack_steps_train, use_soft_argmax=True, device=DEVICE, verbose=False
        )
        model_soft = nn.Sequential(encoder_soft, classifier_soft).to(DEVICE)
        
        print("Evaluating model trained with soft argmax...")
        clean_acc_soft, adv_acc_soft = evaluate_model(
            model_soft, X_val, y_val,
            spec.input.continuous_features, spec.input.categorical_features,
            epsilons, args.attack_steps_eval, args.attack_restarts
        )
        print(f"Results (Soft): Clean={clean_acc_soft:.2%}, Adv={adv_acc_soft:.2%}")
        
        # Store results
        result_entry = {
            "test_case": test_case.name,
            "lr": lr,
            "lam": lam,
            "hard_argmax_clean_acc": clean_acc_hard,
            "hard_argmax_adv_acc": adv_acc_hard,
            "soft_argmax_clean_acc": clean_acc_soft,
            "soft_argmax_adv_acc": adv_acc_soft,
            "clean_acc_diff": clean_acc_soft - clean_acc_hard,
            "adv_acc_diff": adv_acc_soft - adv_acc_hard,
            "target_clean": spec.general_info.target_accuracy_clean,
            "target_adv": spec.general_info.target_accuracy_adv
        }
        results.append(result_entry)
        
        # Save after each test case
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Results saved to {args.output}")
    print('='*60)
    
    # Print summary table
    print("\nCOMPARISON SUMMARY:")
    print(f"{'Test Case':<20} {'Hard Clean':<12} {'Hard Adv':<12} {'Soft Clean':<12} {'Soft Adv':<12} {'Δ Adv':<10}")
    print("-" * 90)
    for r in results:
        print(f"{r['test_case']:<20} {r['hard_argmax_clean_acc']:>10.2%} "
              f"{r['hard_argmax_adv_acc']:>10.2%} {r['soft_argmax_clean_acc']:>10.2%} "
              f"{r['soft_argmax_adv_acc']:>10.2%} {r['adv_acc_diff']:>+8.2%}")

if __name__ == "__main__":
    main()
