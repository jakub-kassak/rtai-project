import argparse
import torch
import torch.nn as nn
from project_code.utils.task_parsing import parse_testcase, Task4
from project_code.adversarial_training import construct_input_boxes
from project_code.utils.formula_parsing import parse
from project_code.utils.training_utils import (
    seed_everything, seed_worker, get_generator,
    load_and_split_data, create_model,
    train_adversarial, evaluate_model
)
from project_code.pgd_attack import EVAL_K, TRAIN_K, EVAL_RESTARTS, TRAIN_RESTARTS

DEVICE = 'cpu'
LAM = 1.0


def train_standard(encoder, classifier, X_train, y_train, num_epochs=10, batch_size=64, lr=0.001):
    """Train encoder with standard supervised learning."""
    model = nn.Sequential(encoder, classifier).to(DEVICE)
    from torch.utils.data import TensorDataset, DataLoader
    dataset = TensorDataset(X_train, y_train)
    
    g = get_generator()
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=g
    )
    
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(num_epochs):
        total_loss, correct, total = 0.0, 0, 0
        
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * X_batch.size(0)
            correct += (outputs.argmax(dim=1) == y_batch).sum().item()
            total += X_batch.size(0)
        
        if epoch % 5 == 0 or epoch == num_epochs - 1:
            print(f"  Epoch {epoch+1}/{num_epochs} - Loss: {total_loss/total:.4f}, Acc: {correct/total:.2%}")
    
    model.eval()
    return encoder


def print_results(name, clean_acc, adv_acc):
    """Print results for a single model."""
    drop = clean_acc - adv_acc
    print(f"\n{name}:")
    print(f"  Clean Accuracy:       {clean_acc:7.2%}")
    print(f"  Adversarial Accuracy: {adv_acc:7.2%}")
    print(f"  Accuracy Drop:        {drop:7.2%}")


def main():
    # --- 2. APPLY SEED ---
    seed_everything(42)
    
    parser = argparse.ArgumentParser(description="Compare Standard vs Adversarial Training")
    parser.add_argument("--spec", type=str, required=True, 
                       help="Path to task4 spec file")
    parser.add_argument("--attack_steps", type=int, default=EVAL_K, 
                       help="PGD steps during evaluation")
    parser.add_argument("--attack_restarts", type=int, default=EVAL_RESTARTS, 
                       help="PGD restarts during evaluation")
    parser.add_argument("--train_epochs", type=int, default=15,
                       help="Training epochs")
    parser.add_argument("--train_adv_steps", type=int, default=TRAIN_K,
                       help="PGD steps during adversarial training")
    parser.add_argument("--start_lambda", type=float, default=1.0,
                       help="Starting lambda for adversarial training")
    parser.add_argument("--lr", type=float, default=0.01,
                       help="Learning rate for adversarial training")
    parser.add_argument("--adaptive_lambda", type=bool, default=True,
                       help="Adaptive lambda for adversarial training")

    args = parser.parse_args()

    global LAM
    LAM = args.start_lambda

    # Load spec and data
    print(f"Loading spec: {args.spec}")
    spec = parse_testcase(args.spec)
    if not isinstance(spec, Task4):
        raise ValueError(f"Expected Task4 spec")

    # Parse formula to get epsilons
    from project_code.utils.formula_parsing import parse

    formula = spec.general_info.formula
    formula = parse(formula)
    base_accuracy_clean = spec.general_info.base_accuracy_clean
    base_accuracy_adv = spec.general_info.base_accuracy_adv
    target_accuracy_clean = spec.general_info.target_accuracy_clean
    target_accuracy_adv = spec.general_info.target_accuracy_adv
    print(f"Base accuracy clean: {base_accuracy_clean}")
    print(f"Base accuracy adv: {base_accuracy_adv}")
    print(f"Target accuracy clean: {target_accuracy_clean}")
    print(f"Target accuracy adv: {target_accuracy_adv}")

    def construct_epsilons(formula, spec):
        n_features = len(spec.input.continuous_features) + sum(len(group)
                                                    for group in spec.input.categorical_features)
        input_x = torch.zeros(n_features, device=DEVICE)
        input_boxes = construct_input_boxes(
            formula, spec.input.continuous_features, spec.input.categorical_features, input_x, n_features)
        epsilons = torch.stack([box.ub for box in input_boxes]).to(DEVICE)
        return epsilons

    epsilons = construct_epsilons(formula, spec)

    print(f"Loading dataset: {spec.input.dataset_path}")
    X_train, X_val, y_train, y_val = load_and_split_data(spec.input.dataset_path, device=DEVICE)
    print(f"Dataset split: {len(X_train)} train, {len(X_val)} validation\n")

    results = {}

    # 1. BASE MODEL (Random Weights)
    print("="*60)
    print("EVALUATING BASE MODEL (Random Weights)")
    print("="*60)
    model_base, _, _ = create_model(spec, initialize_encoder=False, device=DEVICE)
    clean_acc, adv_acc = evaluate_model(
        model_base, X_val, y_val,
        spec.input.continuous_features, spec.input.categorical_features,
        epsilons, args.attack_steps, args.attack_restarts, device=DEVICE
    )
    print_results("Base Model", clean_acc, adv_acc)
    results['Base'] = (clean_acc, adv_acc)

    # 2. STANDARD TRAINING
    print("\n" + "="*60)
    print("TRAINING WITH STANDARD SUPERVISED LEARNING")
    print("="*60)
    model_std, encoder_std, classifier_std = create_model(spec, initialize_encoder=True, device=DEVICE)
    encoder_std = train_standard(encoder_std, classifier_std, X_train, y_train, args.train_epochs)
    model_std = nn.Sequential(encoder_std, classifier_std).to(DEVICE)
    
    print("\nEvaluating standard trained model...")
    clean_acc, adv_acc = evaluate_model(
        model_std, X_val, y_val,
        spec.input.continuous_features, spec.input.categorical_features,
        epsilons, args.attack_steps, args.attack_restarts, device=DEVICE
    )
    print_results("Standard Training", clean_acc, adv_acc)
    results['Standard'] = (clean_acc, adv_acc)

    # 3. ADVERSARIAL TRAINING
    print("\n" + "="*60)
    print("TRAINING WITH ADVERSARIAL TRAINING")
    print("="*60)
    model_adv, encoder_adv, classifier_adv = create_model(spec, initialize_encoder=True, device=DEVICE)
    encoder_adv = train_adversarial(
        encoder_adv, classifier_adv, X_train, y_train,
        spec.input.continuous_features, spec.input.categorical_features,
        num_epochs=args.train_epochs, epsilons=epsilons, attack_steps=args.train_adv_steps,
        target_clean_acc=target_accuracy_clean, target_adv_acc=target_accuracy_adv,
        adaptive_lambda=args.adaptive_lambda, lr=args.lr, lam=LAM, device=DEVICE
    )
    model_adv = nn.Sequential(encoder_adv, classifier_adv).to(DEVICE)
    
    print("\nEvaluating adversarially trained model...")
    clean_acc, adv_acc = evaluate_model(
        model_adv, X_val, y_val,
        spec.input.continuous_features, spec.input.categorical_features,
        epsilons, args.attack_steps, args.attack_restarts, device=DEVICE
    )
    print_results("Adversarial Training", clean_acc, adv_acc)
    results['Adversarial'] = (clean_acc, adv_acc)

    # COMPARISON TABLE
    print("\n" + "="*60)
    print("VALIDATION SET COMPARISON")
    print("="*60)
    print(f"{'Model':<25} {'Clean Acc':<12} {'Adv Acc':<12} {'Drop':<10}")
    print("-" * 60)
    for name, (clean, adv) in results.items():
        print(f"{name:<25} {clean:>10.2%} {adv:>10.2%} {clean-adv:>8.2%}")
    print("="*60)
    print("\n" + "="*60)
    print("TARGETS")
    print("\n" + "="*60)
    print("✅" if results["Adversarial"][0] >= base_accuracy_clean else "❌", f"Base Clean: {base_accuracy_clean} ({results['Adversarial'][0]:.2%})")
    print("✅" if results["Adversarial"][1] >= base_accuracy_adv else "❌", f"Base Adv: {base_accuracy_adv} ({results['Adversarial'][1]:.2%})")
    print("✅" if results["Adversarial"][0] >= target_accuracy_clean else "❌", f"Target Clean: {target_accuracy_clean} ({results['Adversarial'][0]:.2%})")
    print("✅" if results["Adversarial"][1] >= target_accuracy_adv else "❌", f"Target Adv: {target_accuracy_adv} ({results['Adversarial'][1]:.2%})")


if __name__ == "__main__":
    main()