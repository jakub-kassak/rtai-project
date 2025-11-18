import argparse
import sys
from pathlib import Path
import time

import torch
import torch.nn as nn
import numpy as np


from project_code.verify_encoder import solve_task1

from .networks import get_network
from .utils.task_parsing import Task1, Task2, Task3, Task4, parse_testcase
from .utils.formula_parsing import parse as parse_formula

DEVICE = "cpu"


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
    latent_lb = torch.tensor(spec.input.box_lower, dtype=torch.float32, device=DEVICE)
    latent_ub = torch.tensor(spec.input.box_upper, dtype=torch.float32, device=DEVICE)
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
    print(label_count)
    center_label = torch.argmax(classifier(center.unsqueeze(0)), dim=1).item()

    layer_count = len(classifier)
    
    ll = [ None ] * (layer_count + 1)
    uu = [ None ] * (layer_count + 1)
    ll[0] = latent_lb
    uu[0] = latent_ub

    A_lb = [ None ] * (layer_count + 1)
    v_lb = [ None ] * (layer_count + 1)
    A_ub = [ None ] * (layer_count + 1)
    v_ub = [ None ] * (layer_count + 1)

    layer_dims = [ None ] * layer_count
    last_out_dim = in_dim
    for layer_i, layer in enumerate(classifier):
        if isinstance(layer, nn.Linear):
            assert last_out_dim == layer.in_features
            new_out_dim = layer.out_features
        elif isinstance(layer, nn.ReLU) or isinstance(layer, nn.ReLU6) or isinstance(layer, nn.Flatten):
            new_out_dim = last_out_dim
        else:
            print("unrecognized layer", layer)
            assert False
        layer_dims[layer_i] = (last_out_dim, new_out_dim)
        last_out_dim = new_out_dim

    def bound_parameters(layer, dims):
        if isinstance(layer, nn.Linear) or isinstance(layer, nn.Flatten):
            return []
        elif isinstance(layer, nn.ReLU):
            return [ nn.Parameter(torch.zeros((dims[0],))) ]
        elif isinstance(layer, nn.ReLU6):
            return [ nn.Parameter(torch.zeros((dims[0],))), nn.Parameter(torch.zeros((dims[0],))) ]
        else:
            print("unrecognized layer", layer)
            assert False

    alphas = [ bound_parameters(layer, dims) for layer, dims in zip(classifier, layer_dims) ]

    optimizer = torch.optim.Adam(sum(alphas, []), lr=1e-1)

    for iteration in range(100):
        print(alphas)
        optimizer.zero_grad()
    
        # these represent the bounds
        # v_lb <= A_lb*x and A_ub*x <= v_ub
        #A_lb = torch.eye(in_dim)
        #v_lb = ll.clone()
        #A_ub = torch.eye(in_dim)
        #v_ub = uu.clone()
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
                uu[layer_i + 1] = uc + U.clamp_min(0.0) @ uu[0] + U.clamp_max(0.0) @ ll[0]
                ll[layer_i + 1] = lc + L.clamp_min(0.0) @ ll[0] + L.clamp_max(0.0) @ uu[0]
            elif isinstance(layer, nn.ReLU):
                var_count = ll[layer_i].shape[0]
                assert var_count == alphas[layer_i][0].shape[0]
                next_A_lb_diag = torch.zeros((var_count,))
                next_v_lb = torch.zeros((var_count,))
                next_A_ub_diag = torch.zeros((var_count,))
                next_v_ub = torch.zeros((var_count,))
    
                uu[layer_i + 1] = torch.relu(uu[layer_i])
                ll[layer_i + 1] = torch.relu(ll[layer_i])
                for i in range(var_count):
                    l = ll[layer_i][i]
                    u = uu[layer_i][i]
                    if l >= 0.0:
                        next_A_lb_diag[i] = 1.0
                        next_v_lb[i] = 0.0
                        next_A_ub_diag[i] = 1.0
                        next_v_ub[i] = 0.0
                    elif u <= 0.0:
                        next_A_lb_diag[i] = 0.0
                        next_v_lb[i] = 0.0
                        next_A_ub_diag[i] = 0.0
                        next_v_ub[i] = 0.0
                    else:
                        next_A_lb_diag[i] = alphas[layer_i][0][i].clamp(0.0, 1.0)
                        next_v_lb[i] = 0.0
                        lam = u / (u - l)
                        next_A_ub_diag[i] = lam
                        next_v_ub[i] = -lam * l
                A_lb[layer_i + 1] = torch.diag(next_A_lb_diag)
                v_lb[layer_i + 1] = next_v_lb
                A_ub[layer_i + 1] = torch.diag(next_A_ub_diag)
                v_ub[layer_i + 1] = next_v_ub
            elif isinstance(layer, nn.ReLU6):
                var_count = ll[layer_i].shape[0]
                assert var_count == alphas[layer_i][0].shape[0]
                next_A_lb_diag = torch.zeros((var_count,))
                next_v_lb = torch.zeros((var_count,))
                next_A_ub_diag = torch.zeros((var_count,))
                next_v_ub = torch.zeros((var_count,))
    
                uu[layer_i + 1] = torch.relu(uu[layer_i])
                ll[layer_i + 1] = torch.relu(ll[layer_i])
                for i in range(var_count):
                    l = ll[layer_i][i]
                    u = uu[layer_i][i]
                    if l >= 6.0:
                        next_A_lb_diag[i] = 0.0
                        next_v_lb[i] = 6.0
                        next_A_ub_diag[i] = 0.0
                        next_v_ub[i] = 6.0
                    elif u <= 0.0:
                        next_A_lb_diag[i] = 0.0
                        next_v_lb[i] = 0.0
                        next_A_ub_diag[i] = 0.0
                        next_v_ub[i] = 0.0
                    elif 0.0 <= l and u <= 6.0:
                        next_A_lb_diag[i] = 1.0
                        next_v_lb[i] = 0.0
                        next_A_ub_diag[i] = 1.0
                        next_v_ub[i] = 0.0
                    elif u <= 6.0:
                        next_A_lb_diag[i] = alphas[layer_i][0][i].clamp(0.0, 1.0)
                        next_v_lb[i] = 0.0
                        lam = u / (u - l)
                        next_A_ub_diag[i] = lam
                        next_v_ub[i] = -lam * l
                    elif l >= 0.0:
                        lam = (6.0 - l) / (u - l)
                        next_A_lb_diag[i] = lam
                        next_v_lb[i] = l - lam * l

                        alpha = alpha[layer_i][1][i].clamp(0.0, 1.0)
                        next_A_ub_diag[i] = alpha
                        next_v_ub[i] = 6.0 - alpha * 6.0
                    else:
                        alpha = alphas[layer_i][0][i].clamp(0.0, float(6.0 / u))
                        next_A_lb_diag[i] = alpha
                        next_v_lb[i] = 0.0

                        alpha = alphas[layer_i][1][i].clamp(0.0, float(6.0 / (6.0 - l)))
                        next_A_ub_diag[i] = alpha
                        next_v_ub[i] = -alpha * l
                A_lb[layer_i + 1] = torch.diag(next_A_lb_diag)
                v_lb[layer_i + 1] = next_v_lb
                A_ub[layer_i + 1] = torch.diag(next_A_ub_diag)
                v_ub[layer_i + 1] = next_v_ub
            else:
                print("unrecognized layer", layer)
                assert False
    
        lower_bounds = torch.zeros((label_count,))

        separated = True
    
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
            lower_bound = lc + L.clamp_min(0.0) @ ll[0] + L.clamp_max(0.0) @ uu[0]
            if lower_bound < 0:
                separated = False
            lower_bounds[alt_label] = lower_bound

        loss = -lower_bounds.sum()
        print(iteration, ':', loss)
        """
        print("loss.requires_grad:", loss.requires_grad)
        print("lower_bounds.requires_grad:", lower_bounds.requires_grad)
        print("sample A_lb.requires_grad:", A_lb[2].requires_grad)
        print("sample v_lb.requires_grad:", v_lb[2].requires_grad)
        print("ll.requires_grad, uu.requires_grad:", ll.requires_grad, uu.requires_grad)
        """

        if separated:
            return True

        loss.backward()
        
        optimizer.step()

    # Placeholder: real verification logic goes here.

    # In particular your task is to check whether for any latent representation z' within the box
    # defined by latent_lb and latent_ub, the classifier predicts a consistent label (i.e. the label of the center point)
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false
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
    input_x = torch.tensor(spec.input.input, dtype=torch.float32, device=DEVICE)

    # Placeholder: real verification logic goes here.

    # In particular your task is to check whether for any input x' within the perturbation
    # bounds specified by formula (w.r.t., input_x), the composed model classifier(encoder(x')) predicts a consistent label
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false

    return False


def task4(
    spec: Task4,
) -> nn.Module:
    input_dim = spec.input.total_num_features
    continuous_features = spec.input.continuous_features
    categorical_features = spec.input.categorical_features
    base_model = get_network(
        spec.input.encoder_descriptor,
        in_dim=input_dim,
        num_class=50,
        weight_path="",
        device=DEVICE,
        train=True,
    )

    formula = spec.general_info.formula
    base_accuracy_clean = spec.general_info.base_accuracy_clean
    base_accuracy_adv = spec.general_info.base_accuracy_adv
    target_accuracy_clean = spec.general_info.target_accuracy_clean
    target_accuracy_adv = spec.general_info.target_accuracy_adv

    data = np.load(spec.input.dataset_path)
    X, y = data["X"], data["y"]
    print(f"Loaded dataset from {spec.input.dataset_path} with {len(X)} samples.")


    # Placeholder: real training logic goes here.
    # In particular your task is to train the base_model on the dataset located at dataset_path
    # such that after training the model achieves higher than target_accuracy_clean on clean samples
    # and higher than target_accuracy_adv on adversarial samples generated within the perturbation bounds specified by formula.

    trained_model = base_model  # Replace with actual trained model
    return trained_model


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
        trained_model = task4(spec)  # type: ignore
        save_path = Path("trained_model.pth")
        torch.save(trained_model.state_dict(), save_path)
        print(f"Trained model saved to {save_path}")
    else:
        print(f"Unknown task type: {spec.general_info.type!r}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
