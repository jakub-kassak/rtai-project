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
    center_label = torch.argmax(classifier(center.unsqueeze(0)), dim=1).item()

    # Placeholder: real verification logic goes here.

    # In particular your task is to check whether for any latent representation z' within the box
    # defined by latent_lb and latent_ub, the classifier predicts a consistent label (i.e. the label of the center point)
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false
    return None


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

    return None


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
    print(
        f"Loaded dataset from {spec.input.dataset_path} with {len(X)} samples.")

    # Placeholder: real training logic goes here.
    # In particular your task is to train the base_model on the dataset located at dataset_path
    # such that after training the model achieves higher than target_accuracy_clean on clean samples
    # and higher than target_accuracy_adv on adversarial samples generated within the perturbation bounds specified by formula.

    trained_model = base_model  # Replace with actual trained model
    return trained_model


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

        print("verified" if result else "not verified", )
        if reference_verified is not None and reference_verified != result:
            print(
                f"[warning] analysis result ({result}) differs from reference verified label ({reference_verified})",
                file=sys.stderr,
            )
        if spec.general_info.task_type == "type1" and ( end - start ) > spec.general_info.time:
            print(
                f"[warning] time {spec.general_info.time}s exceeded (time needed: {end - start:.2f}s",
                file=sys.stderr,
            )
            raise Exception("Time limit exceeded")
    elif spec.general_info.task_type == "type4":
        trained_model = task4(spec)  # type: ignore
        save_path = Path("trained_model.pth")
        torch.save(trained_model.state_dict(), save_path)
        print(f"Trained model saved to {save_path}")
    else:
        print(
            f"Unknown task type: {spec.general_info.type!r}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
