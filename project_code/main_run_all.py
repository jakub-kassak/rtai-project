import argparse
import sys
from pathlib import Path
import time

import torch
import torch.nn as nn
import numpy as np


from project_code.adversarial_training import EVAL_K, evaluate_model, init_train, train
from project_code.verify_encoder import compute_min_output_box, solve_task1

from .networks import get_network
from .utils.task_parsing import Task1, Task2, Task3, Task4, parse_testcase
from .utils.formula_parsing import parse as parse_formula

import torch
torch.manual_seed(41)
torch.cuda.manual_seed(41)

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
) -> nn.Module:
    input_dim = spec.input.total_num_features
    continuous_features = spec.input.continuous_features
    categorical_features = spec.input.categorical_features
    base_encoder = get_network(
        spec.input.encoder_descriptor,
        in_dim=input_dim,
        num_class=50,
        weight_path="",
        device=DEVICE,
        train=True,
    )
    latent_dim = int(spec.input.encoder_descriptor.split("_")[-1])
    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=latent_dim,
        num_class=2,
        weight_path=spec.classifier.weight_path,
        device=DEVICE,
    )

    formula = spec.general_info.formula
    parsed_formula = parse_formula(formula)

    base_accuracy_clean = spec.general_info.base_accuracy_clean
    base_accuracy_adv = spec.general_info.base_accuracy_adv
    target_accuracy_clean = spec.general_info.target_accuracy_clean
    target_accuracy_adv = spec.general_info.target_accuracy_adv

    data = np.load(spec.input.dataset_path)
    X, y = data["X"], data["y"]
    print(
        f"Loaded dataset from {spec.input.dataset_path} with {len(X)} samples.")

    # Placeholder: real training logic goes here.
    # In particular your task is to train the base_model on the dataset located at dataset_path
    # such that after training the model achieves higher than target_accuracy_clean on clean samples
    # and higher than target_accuracy_adv on adversarial samples generated within the perturbation bounds specified by formula.

    print(f"Model size: {count_parameters(base_encoder) / 1000:.1f}k")
    print(f"expected base accuracy clean: {base_accuracy_clean}")
    print(f"expected base accuracy adv: {base_accuracy_adv}")
    print(f'Expected training time: {spec.general_info.time / 60:.1f} minutes')
    train_loader, test_loader, model, cat_indices, opt, epsilons = init_train(continuous_features, categorical_features,
                                                                              parsed_formula, X, y, base_encoder, classifier)
    evaluate_model(model, "Base Model", test_loader,
                   epsilons, EVAL_K, cat_indices, categorical_features)

    start = time.time()
    train(train_loader, test_loader, model, cat_indices, opt, epsilons)
    end = time.time()
    print(f"expected target accuracy clean: {target_accuracy_clean}")
    print(f"expected target accuracy adv: {target_accuracy_adv}")

    evaluate_model(model, "Trained Model", test_loader,
                   epsilons, EVAL_K, cat_indices, categorical_features)
    print(f'training time: {( end - start )/60:.1f} minutes')
    return base_encoder


def main():
    # THIS FUNCTION SHOULD NOT BE CHANGED - IT DEFINES THE FORMAT WE EXPECT TO RUN YOUR CODE WITH. ALL INFORMATION ABOUT THE TASK IS PASSED VIA THE SPEC FILE.
    parser = argparse.ArgumentParser(
        description="RTAI25 Project - Fair Representations")
    parser.add_argument(
        "--spec",
        type=str,
        help="Path to the specification file describing the task",
    )
    args = parser.parse_args()

    def find_testcases(path_str):
        p = Path(path_str)
        if p.is_file():
            return [p]
        if not p.exists():
            raise FileNotFoundError(f"No such file or directory: {path_str}")
        exts = {".toml", ".json", ".yaml", ".yml", ".txt"}
        files = [f for f in p.rglob(
            "*") if f.is_file() and f.suffix.lower() in exts]
        files.sort()
        return files

    spec_paths = find_testcases(args.spec)

    if not spec_paths:
        print("No spec files found", file=sys.stderr)
        sys.exit(1)

    for spec_path in spec_paths:
        print(f"Processing spec: {spec_path}")
        spec = parse_testcase(str(spec_path))

        # The task itself will not see the verified field, so we remove it here.
        reference_verified = getattr(spec.general_info, "verified", None)
        if hasattr(spec.general_info, "verified"):
            spec.general_info.verified = None

        task_type = spec.general_info.task_type
        if task_type in ["type1", "type2", "type3"]:
            start = time.perf_counter()
            if task_type == "type1":
                start = time.time()
                result = task1(spec)  # type: ignore
                end = time.time()
                print(f"Elapsed time: {end - start:.3f} seconds")
            elif task_type == "type2":
                result = task2(spec)  # type: ignore
            else:  # type3
                result = task3(spec)  # type: ignore
            elapsed = time.perf_counter() - start

            print("verified" if result else "not verified")
            if reference_verified is not None and reference_verified != result:
                print(
                    f"[warning] analysis result ({result}) differs from reference verified label ({reference_verified})",
                    file=sys.stderr,
                )
            else:
                print(" correct")
            if spec.general_info.time <= elapsed:
                raise Exception("time exceeded")
        elif task_type == "type4":
            trained_model = task4(spec)  # type: ignore
            save_path = Path(f"trained_model_{spec_path.stem}.pth")
            torch.save(trained_model.state_dict(), save_path)
            print(f"Trained model saved to {save_path}")
        else:
            print(f"Unknown task type: {task_type!r}", file=sys.stderr)
            continue
        print()


if __name__ == "__main__":
    main()
