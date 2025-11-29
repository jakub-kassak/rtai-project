import argparse
import torch
import torch.nn as nn
import numpy as np
import random
import os
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from project_code.utils.task_parsing import parse_testcase, Task4
from project_code.networks import get_network
from project_code.pgd_attack import pgd_attack_simple

# --- 1. SEEDING UTILITIES ---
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

# ---------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
LAM = .5
# DEVICE = 'cpu' # Uncomment to force CPU

def load_and_split_data(dataset_path: str, test_size: float = 0.2):
    """Load dataset and split into train/validation sets."""
    data = np.load(dataset_path)
    X, y = data["X"], data["y"]
    
    # Stratified split with fixed random_state
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Convert to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
    y_train = torch.tensor(y_train, dtype=torch.long, device=DEVICE)
    X_val = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
    y_val = torch.tensor(y_val, dtype=torch.long, device=DEVICE)
    
    return X_train, X_val, y_train, y_val


def create_model(spec: Task4, initialize_encoder: bool = True):
    """Create encoder + classifier model."""
    encoder = get_network(
        spec.input.encoder_descriptor,
        in_dim=spec.input.total_num_features,
        num_class=50,
        weight_path="" if initialize_encoder else spec.input.weights_path if hasattr(spec.input, 'weights_path') else "",
        device=DEVICE,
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
        device=DEVICE
    )
    
    model = nn.Sequential(encoder, classifier).to(DEVICE)
    return model, encoder, classifier


def train_standard(encoder, classifier, X_train, y_train, num_epochs=10, batch_size=64, lr=0.001):
    """Train encoder with standard supervised learning."""
    model = nn.Sequential(encoder, classifier).to(DEVICE)
    dataset = TensorDataset(X_train, y_train)
    
    # --- UPDATED DATALOADER WITH SEEDING ---
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True,
        worker_init_fn=seed_worker, # Seeds workers if num_workers > 0
        generator=g                 # Seeds the shuffling mechanism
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


def train_adversarial(encoder, classifier, X_train, y_train, continuous_features, categorical_features,
                     num_epochs=10, batch_size=64, lr=0.001, epsilon=0.3, attack_steps=10):
    """Train encoder with adversarial training."""
    model = nn.Sequential(encoder, classifier).to(DEVICE)
    dataset = TensorDataset(X_train, y_train)
    
    # --- UPDATED DATALOADER WITH SEEDING ---
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=g
    )
    
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(num_epochs):
        model.train()
        total_clean, total_adv, correct_clean, correct_adv, total = 0.0, 0.0, 0, 0, 0
        
        for X_batch, y_batch in loader:
            # Generate adversarial examples
            model.eval()
            X_adv = pgd_attack_simple(
                model, X_batch, y_batch, continuous_features, categorical_features,
                epsilon, attack_steps, num_restarts=1, device=DEVICE
            )
            model.train()
            
            # Combined training
            optimizer.zero_grad()
            out_clean = model(X_batch)
            out_adv = model(X_adv)
            loss = criterion(out_clean, y_batch) + LAM * criterion(out_adv, y_batch)
            loss.backward()
            optimizer.step()
            
            # Stats
            total_clean += criterion(out_clean, y_batch).item() * X_batch.size(0)
            total_adv += criterion(out_adv, y_batch).item() * X_batch.size(0)
            correct_clean += (out_clean.argmax(dim=1) == y_batch).sum().item()
            correct_adv += (out_adv.argmax(dim=1) == y_batch).sum().item()
            total += X_batch.size(0)
        
        if epoch % 5 == 0 or epoch == num_epochs - 1:
            print(f"  Epoch {epoch+1}/{num_epochs} - Clean: {correct_clean/total:.2%}, Adv: {correct_adv/total:.2%}")
    
    model.eval()
    return encoder


def evaluate_model(model, X_val, y_val, continuous_features, categorical_features,
                  epsilon, attack_steps, attack_restarts, batch_size=64):
    """Evaluate model on validation set with clean and adversarial examples."""
    model.eval()
    dataset = TensorDataset(X_val, y_val)
    
    # --- UPDATED DATALOADER (Optional for validation but good practice) ---
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False,
        worker_init_fn=seed_worker,
        generator=g
    )
    
    total_clean_correct, total_adv_correct, total = 0, 0, 0
    
    for X_batch, y_batch in loader:
        # Clean accuracy
        with torch.no_grad():
            out_clean = model(X_batch)
            total_clean_correct += (out_clean.argmax(dim=1) == y_batch).sum().item()
        
        # Adversarial accuracy
        X_adv = pgd_attack_simple(
            model, X_batch, y_batch, continuous_features, categorical_features,
            epsilon, attack_steps, num_restarts=attack_restarts, device=DEVICE
        )
        with torch.no_grad():
            out_adv = model(X_adv)
            total_adv_correct += (out_adv.argmax(dim=1) == y_batch).sum().item()
        
        total += X_batch.size(0)
    
    clean_acc = total_clean_correct / total
    adv_acc = total_adv_correct / total
    return clean_acc, adv_acc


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
    parser.add_argument("--epsilon", type=float, default=0.5, 
                       help="L_inf epsilon for attacks")
    parser.add_argument("--attack_steps", type=int, default=80, 
                       help="PGD steps during evaluation")
    parser.add_argument("--attack_restarts", type=int, default=3, 
                       help="PGD restarts during evaluation")
    parser.add_argument("--train_epochs", type=int, default=15,
                       help="Training epochs")
    parser.add_argument("--train_adv_steps", type=int, default=10,
                       help="PGD steps during adversarial training")
    args = parser.parse_args()

    # Load spec and data
    print(f"Loading spec: {args.spec}")
    spec = parse_testcase(args.spec)
    if not isinstance(spec, Task4):
        raise ValueError(f"Expected Task4 spec")

    print(f"Loading dataset: {spec.input.dataset_path}")
    X_train, X_val, y_train, y_val = load_and_split_data(spec.input.dataset_path)
    print(f"Dataset split: {len(X_train)} train, {len(X_val)} validation\n")

    results = {}

    # 1. BASE MODEL (Random Weights)
    print("="*60)
    print("EVALUATING BASE MODEL (Random Weights)")
    print("="*60)
    model_base, _, _ = create_model(spec, initialize_encoder=False)
    clean_acc, adv_acc = evaluate_model(
        model_base, X_val, y_val,
        spec.input.continuous_features, spec.input.categorical_features,
        args.epsilon, args.attack_steps, args.attack_restarts
    )
    print_results("Base Model", clean_acc, adv_acc)
    results['Base'] = (clean_acc, adv_acc)

    # 2. STANDARD TRAINING
    print("\n" + "="*60)
    print("TRAINING WITH STANDARD SUPERVISED LEARNING")
    print("="*60)
    model_std, encoder_std, classifier_std = create_model(spec, initialize_encoder=True)
    encoder_std = train_standard(encoder_std, classifier_std, X_train, y_train, args.train_epochs)
    model_std = nn.Sequential(encoder_std, classifier_std).to(DEVICE)
    
    print("\nEvaluating standard trained model...")
    clean_acc, adv_acc = evaluate_model(
        model_std, X_val, y_val,
        spec.input.continuous_features, spec.input.categorical_features,
        args.epsilon, args.attack_steps, args.attack_restarts
    )
    print_results("Standard Training", clean_acc, adv_acc)
    results['Standard'] = (clean_acc, adv_acc)

    # 3. ADVERSARIAL TRAINING
    print("\n" + "="*60)
    print("TRAINING WITH ADVERSARIAL TRAINING")
    print("="*60)
    model_adv, encoder_adv, classifier_adv = create_model(spec, initialize_encoder=True)
    encoder_adv = train_adversarial(
        encoder_adv, classifier_adv, X_train, y_train,
        spec.input.continuous_features, spec.input.categorical_features,
        args.train_epochs, epsilon=args.epsilon, attack_steps=args.train_adv_steps
    )
    model_adv = nn.Sequential(encoder_adv, classifier_adv).to(DEVICE)
    
    print("\nEvaluating adversarially trained model...")
    clean_acc, adv_acc = evaluate_model(
        model_adv, X_val, y_val,
        spec.input.continuous_features, spec.input.categorical_features,
        args.epsilon, args.attack_steps, args.attack_restarts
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


if __name__ == "__main__":
    main()