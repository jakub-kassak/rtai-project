import argparse
import sys
import json
from pathlib import Path
import time

import torch
import torch.nn as nn
import numpy as np


from project_code.adversarial_training import construct_input_boxes
from project_code.utils.training_utils import create_model, train_adversarial, load_data, evaluate_model
from project_code.pgd_attack import TRAIN_K, EVAL_K, EVAL_RESTARTS
from project_code.verify_encoder import compute_min_output_box, solve_task1

from .networks import get_network
from .utils.task_parsing import Task1, Task2, Task3, Task4, parse_testcase
from .utils.formula_parsing import parse as parse_formula

import torch

DEVICE = "cuda" if torch.cuda.is_available(
) else "mps" if torch.backends.mps.is_available() else "cpu"
DEVICE = 'cpu'

def count_parameters(model: nn.Module) -> int:
    """Counts the total number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def task1(
    spec: Task1,
) -> bool:
    in_dim = spec.input.total_num_features
    encoder = get_network(
        spec.network.descriptor,
        in_dim=in_dim,
        num_class=50,
        weight_path=spec.network.weight_path,
        device=DEVICE,
    )
    formula = spec.general_info.formula
    parsed_formula = parse_formula(formula)
    continuous_features = spec.input.continuous_features
    categorical_features = spec.input.categorical_features
    input_x = torch.tensor(
        spec.input.input, dtype=torch.float32, device=DEVICE)
    target = torch.tensor(
        spec.input.target, dtype=torch.float32, device=DEVICE)
    target_lb, target_ub = target[:50], target[50:]

    # Placeholder: real verification logic goes here.

    # In particular your task is to check whether for any input x' within the perturbation
    # bounds specified by formula, the encoded representation z' = encoder(x') is
    # (1) within the target bounds [target_lb, target_ub] -> return true
    # (2) not within the target bounds -> not false
    return solve_task1(encoder, parsed_formula, continuous_features, categorical_features, input_x, target_lb, target_ub)


def task2(
    spec: Task2,
) -> bool:
    in_dim = spec.input.latent_dim
    latent_lb = torch.tensor(spec.input.box_lower,
                             dtype=torch.float32, device=DEVICE)
    latent_ub = torch.tensor(spec.input.box_upper,
                             dtype=torch.float32, device=DEVICE)
    center = (latent_lb + latent_ub) / 2
    classifier = get_network(
        spec.network.descriptor,
        in_dim=in_dim,
        num_class=2,
        weight_path=spec.network.weight_path,
        device=DEVICE,
    )
    center_prediction = classifier(center.unsqueeze(0))
    label_count = center_prediction.numel()
    center_label = torch.argmax(classifier(center.unsqueeze(0)), dim=1).item()

    # Placeholder: real verification logic goes here.

    # In particular your task is to check whether for any latent representation z' within the box
    # defined by latent_lb and latent_ub, the classifier predicts a consistent label (i.e. the label of the center point)
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false
    return solve_task2(classifier, latent_lb, latent_ub, in_dim, label_count, center_label)


def solve_task2(classifier, latent_lb, latent_ub, in_dim, label_count, center_label):
    layer_count = len(classifier)

    ll = [None] * (layer_count + 1)
    uu = [None] * (layer_count + 1)
    ll[0] = latent_lb
    uu[0] = latent_ub

    nn_widths = [None] * (layer_count + 1)
    nn_widths[0] = in_dim
    for layer_i, layer in enumerate(classifier):
        if isinstance(layer, nn.Linear):
            assert nn_widths[layer_i] == layer.in_features
            nn_widths[layer_i + 1] = layer.out_features
            new_out_dim = layer.out_features
        elif isinstance(layer, nn.ReLU) or isinstance(layer, nn.ReLU6) or isinstance(layer, nn.Flatten):
            nn_widths[layer_i + 1] = nn_widths[layer_i]
        else:
            print("unrecognized layer", layer)
            assert False

    A_lb = [None] * (layer_count + 1)
    v_lb = [None] * (layer_count + 1)
    A_ub = [None] * (layer_count + 1)
    v_ub = [None] * (layer_count + 1)

    def bound_parameters(layer, in_features):
        if isinstance(layer, nn.Linear) or isinstance(layer, nn.Flatten):
            return []
        elif isinstance(layer, nn.ReLU):
            return [nn.Parameter(torch.zeros((in_features,)))]
        elif isinstance(layer, nn.ReLU6):
            return [nn.Parameter(torch.zeros((in_features,))), nn.Parameter(torch.zeros((in_features,)))]
        else:
            print("unrecognized layer", layer)
            assert False

    alphas = [bound_parameters(layer, in_features)
              for layer, in_features in zip(classifier, nn_widths[:-1])]

    optimizer = torch.optim.Adam(sum(alphas, []), lr=1e-1)

    for iteration in range(100):
        optimizer.zero_grad()

        # these represent the bounds
        # v_lb <= A_lb*x and A_ub*x <= v_ub
        # A_lb = torch.eye(in_dim)
        # v_lb = ll.clone()
        # A_ub = torch.eye(in_dim)
        # v_ub = uu.clone()
        # the diagonal elements of A_lb and A_ub should always be all 1

        for layer_i, layer in enumerate(classifier):
            if isinstance(layer, nn.Flatten):
                var_count = ll[layer_i].shape[0]
                A_lb[layer_i + 1] = torch.eye(var_count)
                v_lb[layer_i + 1] = torch.zeros((var_count,))
                A_ub[layer_i + 1] = torch.eye(var_count)
                v_ub[layer_i + 1] = torch.zeros((var_count,))
            elif isinstance(layer, nn.Linear):
                W = layer.weight.detach()
                b = layer.bias.detach()
                A_lb[layer_i + 1] = A_ub[layer_i + 1] = W
                v_lb[layer_i + 1] = v_ub[layer_i + 1] = b
                U = W
                uc = b
                L = W
                lc = b
                for i in range(layer_i, 1, -1):
                    U_pos = U.clamp_min(0.0)
                    U_neg = U.clamp_max(0.0)
                    uc = uc + U_pos @ v_ub[i] + U_neg @ v_lb[i]
                    U = U_pos @ A_ub[i] + U_neg @ A_lb[i]
                    L_pos = L.clamp_min(0.0)
                    L_neg = L.clamp_max(0.0)
                    lc = lc + L_pos @ v_lb[i] + L_neg @ v_ub[i]
                    L = L_pos @ A_lb[i] + L_neg @ A_ub[i]
                uu[layer_i + 1] = uc + \
                    U.clamp_min(0.0) @ uu[0] + U.clamp_max(0.0) @ ll[0]
                ll[layer_i + 1] = lc + \
                    L.clamp_min(0.0) @ ll[0] + L.clamp_max(0.0) @ uu[0]
            elif isinstance(layer, nn.ReLU):
                var_count = nn_widths[layer_i]
                next_A_lb_diag = torch.zeros((var_count,))
                next_v_lb = torch.zeros((var_count,))
                next_A_ub_diag = torch.zeros((var_count,))
                next_v_ub = torch.zeros((var_count,))

                ls = ll[layer_i]
                us = uu[layer_i]

                uu[layer_i + 1] = torch.relu(us)
                ll[layer_i + 1] = torch.relu(ls)

                m_right = (ls >= 0.0)
                m_left = (us <= 0.0)
                m_wide = (ls < 0.0) & (us > 0.0)

                # full right

                next_A_lb_diag[m_right] = 1.0
                next_A_ub_diag[m_right] = 1.0

                # full left (everything zero (is already))

                # wide

                next_A_lb_diag[m_wide] = alphas[layer_i][0][m_wide].clamp(
                    0.0, 1.0)

                lam = us / (us - ls)
                next_A_ub_diag[m_wide] = lam[m_wide]
                next_v_ub[m_wide] = -ls[m_wide] * lam[m_wide]

                A_lb[layer_i + 1] = torch.diag(next_A_lb_diag)
                v_lb[layer_i + 1] = next_v_lb
                A_ub[layer_i + 1] = torch.diag(next_A_ub_diag)
                v_ub[layer_i + 1] = next_v_ub
            elif isinstance(layer, nn.ReLU6):
                var_count = nn_widths[layer_i]

                ls = ll[layer_i]
                us = uu[layer_i]

                relu6 = nn.ReLU6()
                uu[layer_i + 1] = relu6(us)
                ll[layer_i + 1] = relu6(ls)

                lb_alphas = alphas[layer_i][0]
                ub_alphas = alphas[layer_i][1]

                next_A_lb_diag = torch.zeros((var_count,))
                next_v_lb = torch.zeros((var_count,))
                next_A_ub_diag = torch.zeros((var_count,))
                next_v_ub = torch.zeros((var_count,))

                six = 6.0
                m_full_right = (ls >= six)
                m_full_left = (us <= 0.0)
                m_middle = (ls >= 0.0) & (us <= six)
                m_mid_right = (ls >= 0.0) & (ls < six) & (us > six)
                m_mid_left = (us > 0.0) & (us <= six) & (ls < 0.0)
                m_wide = (ls < 0.0) & (us > six)

                # full right

                next_v_lb[m_full_right] = 6.0
                next_v_ub[m_full_right] = 6.0

                # full left (everything zero (is already))

                # middle

                next_A_lb_diag[m_middle] = 1.0
                next_A_ub_diag[m_middle] = 1.0

                # mid right

                mid_right_lams = (six - ls) / (us - ls)
                next_A_lb_diag[m_mid_right] = mid_right_lams[m_mid_right]
                next_v_lb[m_mid_right] = ls[m_mid_right] * \
                    (1.0 - mid_right_lams[m_mid_right])

                mid_right_alphas = ub_alphas.clamp(0.0, 1.0)
                next_A_ub_diag[m_mid_right] = mid_right_alphas[m_mid_right]
                next_v_ub[m_mid_right] = 6.0 * \
                    (1.0 - mid_right_alphas[m_mid_right])

                # mid left

                mid_left_lams = us / (us - ls)
                next_A_ub_diag[m_mid_left] = mid_left_lams[m_mid_left]
                next_v_ub[m_mid_left] = -ls[m_mid_left] * \
                    mid_left_lams[m_mid_left]

                next_A_lb_diag[m_mid_left] = lb_alphas[m_mid_left].clamp(
                    0.0, 1.0)

                # wide

                wide_max_lb_lams = six / us
                next_A_lb_diag[m_wide] = lb_alphas[m_wide].clamp_min(
                    0.0).clamp_max(wide_max_lb_lams[m_wide])

                wide_max_ub_lams = six / (six - ls)
                wide_ub_alphas = ub_alphas.clamp_min(
                    0.0).clamp_max(wide_max_ub_lams)
                next_A_ub_diag[m_wide] = wide_ub_alphas[m_wide]
                next_v_ub[m_wide] = six * (1 - wide_ub_alphas[m_wide])

                A_lb[layer_i + 1] = torch.diag(next_A_lb_diag)
                v_lb[layer_i + 1] = next_v_lb
                A_ub[layer_i + 1] = torch.diag(next_A_ub_diag)
                v_ub[layer_i + 1] = next_v_ub
            else:
                print("unrecognized layer", layer)
                assert False

        separation_lower_bounds = torch.zeros((label_count,))

        for alt_label in range(label_count):
            if alt_label == center_label:
                continue
            # we are interested in showing last_layer[center_label] >= last_layer[alt_label]
            # we want a lower bound on last_layer[center_label] - last_layer[alt_label]
            L = torch.zeros((1, label_count))
            L[0, center_label] = 1.0
            L[0, alt_label] = -1.0
            lc = torch.tensor(0.0)
            for i in range(layer_count, 1, -1):
                L_pos = L.clamp_min(0.0)
                L_neg = L.clamp_max(0.0)
                lc = lc + L_pos @ v_lb[i] + L_neg @ v_ub[i]
                L = L_pos @ A_lb[i] + L_neg @ A_ub[i]
            lower_bound = lc + \
                L.clamp_min(0.0) @ ll[0] + L.clamp_max(0.0) @ uu[0]
            separation_lower_bounds[alt_label] = lower_bound

        others_mask = torch.ones(label_count, dtype=bool)
        others_mask[center_label] = False

        alt_separation_bounds = separation_lower_bounds[others_mask]

        print("iteration", iteration)
        print("separations:", alt_separation_bounds)

        loss = nn.Softplus()(-alt_separation_bounds).sum()
        print("loss:", loss)

        if (alt_separation_bounds > 0.0).all():
            return True

        loss.backward()

        optimizer.step()
    return False


def task3(
    spec: Task3,
) -> bool:
    in_dim = spec.input.total_num_features
    encoder = get_network(
        spec.encoder.descriptor,
        in_dim=in_dim,
        num_class=50,
        weight_path=spec.encoder.weight_path,
        device=DEVICE,
    )
    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=50,
        num_class=2,
        weight_path=spec.classifier.weight_path,
        device=DEVICE,
    )

    formula = spec.general_info.formula
    parsed_formula = parse_formula(formula)
    continuous_features = spec.input.continuous_features
    categorical_features = spec.input.categorical_features
    input_x = torch.tensor(
        spec.input.input, dtype=torch.float32, device=DEVICE)

    # Placeholder: real verification logic goes here.

    # In particular your task is to check whether for any input x' within the perturbation
    # bounds specified by formula (w.r.t., input_x), the composed model classifier(encoder(x')) predicts a consistent label
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false

    latent_lb, latent_ub = compute_min_output_box(
        encoder, parsed_formula, continuous_features, categorical_features, input_x)
    assert (latent_lb <= latent_ub).all()

    center = (latent_lb + latent_ub) / 2
    center_prediction = classifier(center.unsqueeze(0))
    label_count = center_prediction.numel()
    center_label = torch.argmax(classifier(center.unsqueeze(0)), dim=1).item()

    return solve_task2(classifier, latent_lb, latent_ub, 50, label_count, center_label)


def task4(
    spec: Task4,
    path: str,
) -> nn.Module:
    # 1. Get test case name
    test_case_name = Path(path).name
    
    print(f"Running task4 for {test_case_name}")

    # 2. Load hyperparameters
    hyperparams_file = "hyperparameter_results.json"
    best_params = None
    if Path(hyperparams_file).exists():
        try:
            with open(hyperparams_file, 'r') as f:
                results = json.load(f)
                # Filter for this test case
                tc_results = [r for r in results if r["test_case"] == test_case_name]
                def key(x):
                    clean_acc = x["clean_acc_mean"]
                    adv_acc = x["adv_acc_mean"]
                    target_clean = x["target_clean"]
                    target_adv = x["target_adv"]
                    return max(0, clean_acc - target_clean )**0.95 * max(0, adv_acc - target_adv )**1.1 + min(0, clean_acc - target_clean ) + min(0, adv_acc - target_adv)
                if tc_results:
                    best_params = max(tc_results, key=key)
                    print(f"Found best params: lr={best_params['lr']}, lam={best_params['lam']}, "
                          f"epochs={best_params['best_num_epochs']}, soft_argmax={best_params['use_soft_argmax']}")
        except Exception as e:
            print(f"Error loading hyperparameters: {e}")
    
    if best_params is None:
        print("Using default hyperparameters")
        best_params = {
            "lr": 0.01,
            "lam": 1.0,
            "best_num_epochs": 10,
            "use_soft_argmax": False
        }

    # 3. Construct epsilons
    formula = spec.general_info.formula
    parsed_formula = parse_formula(formula)
    n_features = len(spec.input.continuous_features) + sum(
        len(group) for group in spec.input.categorical_features
    )
    input_x = torch.zeros(n_features, device=DEVICE)
    input_boxes = construct_input_boxes(
        parsed_formula, spec.input.continuous_features, 
        spec.input.categorical_features, input_x, n_features
    )
    epsilons = torch.stack([box.ub for box in input_boxes]).to(DEVICE)

    # 4. Load data
    X, y = load_data(spec.input.dataset_path, device=DEVICE)
    print(f"Loaded dataset from {spec.input.dataset_path} with {len(X)} samples.")
    
    # 5. Create model
    model, encoder, classifier = create_model(spec, initialize_encoder=False, device=DEVICE)
    
    # 6. Train
    print("Starting adversarial training...")
    start = time.time()
    encoder = train_adversarial(
        encoder, classifier, X, y,
        spec.input.continuous_features, spec.input.categorical_features,
        epsilons, num_epochs=20,
        lr=best_params['lr'], lam=best_params['lam'],
        attack_steps=TRAIN_K, use_soft_argmax=best_params['use_soft_argmax'],
        device=DEVICE, verbose=True, target_adv_acc=spec.general_info.target_accuracy_adv,
        target_clean_acc=spec.general_info.target_accuracy_clean
    )
    end = time.time()
    print(f"Training finished in {(end - start)/60:.1f} minutes")
    
    # # 7. Evaluate
    # print("Evaluating trained model...")
    # model = nn.Sequential(encoder, classifier).to(DEVICE)
    # clean_acc, adv_acc = evaluate_model(
    #     model,
    #     X, y,
    #     spec.input.continuous_features, spec.input.categorical_features,
    #     epsilons, attack_steps=EVAL_K, attack_restarts=EVAL_RESTARTS,
    #     use_soft_argmax=False,
    #     device=DEVICE,
    #     verbose=True
    # )
    
    # print(f"Final Clean Accuracy: {clean_acc:.2%}")
    print(f"Target Clean: {spec.general_info.target_accuracy_clean:.2%}")
    print(f"Target Adv: {spec.general_info.target_accuracy_adv:.2%}")
    
    return encoder


def main():
    # THIS FUNCTION SHOULD NOT BE CHANGED - IT DEFINES THE FORMAT WE EXPECT TO RUN YOUR CODE WITH. ALL INFORMATION ABOUT THE TASK IS PASSED VIA THE SPEC FILE.
    parser = argparse.ArgumentParser(description="RTAI25 Project - Fair Representations")
    parser.add_argument(
        "--spec",
        type=str,
        help="Path to the specification file describing the task",
    )
    args = parser.parse_args()

    spec = parse_testcase(args.spec)

    # The task itself will not see the verified field, so we remove it here (our final testcases will not even contain the field).
    # It is to aid you in developing, i.e., to compare your analysis result with the reference label.
    reference_verified = getattr(spec.general_info, "verified", None)
    if hasattr(spec.general_info, "verified"):
        spec.general_info.verified = None

    if spec.general_info.task_type in ["type1", "type2", "type3"]:
        if spec.general_info.task_type == "type1":
            start = time.time()
            result = task1(spec)  # type: ignore
            end = time.time()
            print(f"Elapsed time: {end - start:.3f} seconds")
        elif spec.general_info.task_type == "type2":
            result = task2(spec)  # type: ignore
        elif spec.general_info.task_type == "type3":
            result = task3(spec)  # type: ignore

        print("verified" if result else "not verified")
        if reference_verified is not None and reference_verified != result:
            print(
                f"[warning] analysis result ({result}) differs from reference verified label ({reference_verified})",
                file=sys.stderr,
            )
        else: 
            print(" correct")
    elif spec.general_info.task_type == "type4":
        trained_model = task4(spec, args.spec)  # type: ignore
        save_path = Path("trained_model.pth")
        torch.save(trained_model.state_dict(), save_path)
        print(f"Trained model saved to {save_path}")
    else:
        print(
            f"Unknown task type: {spec.general_info.type!r}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
