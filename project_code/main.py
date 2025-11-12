import argparse
import re
import sys
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import numpy as np

import gurobipy as gp
from gurobipy import GRB

from project_code.box import AbstractBox, propagate_sample
from project_code.verify_en import EncModel

from .networks import get_network
from .utils.task_parsing import Task, Task1, Task2, Task3, Task4, parse_testcase
from .utils.formula_parsing import Abs, And, Cmp, Float, Sub, Var, parse as parse_formula, Formula

DEVICE = "cpu"

reg_x = re.compile(r'x\[(\d+):(\d+)]')
reg_x_orig = re.compile(r'x_orig\[(\d+):(\d+)]')

eps = 1


def h(clause: Formula, x: torch.Tensor, ub: torch.Tensor, lb: torch.Tensor):
    match clause:
        case And(left=l, right=r):
            h(l, x, ub, lb)
            h(r, x, ub, lb)
        case Cmp(op=op, left=Abs(inner=Sub(left=Var(name=n1), right=Var(name=n2))), right=Float(value=val)) \
                if (n1 := reg_x.fullmatch(n1)) and (n2 := reg_x_orig.fullmatch(n2)) \
                and op in ['<=', '<']:
            s1, e1 = map(int, n1.groups())
            s2, e2 = map(int, n2.groups())
            assert s1 == s2 and e1 == e2
            lb[s1:e1] = x[s2:e2] - val
            ub[s1:e1] = x[s2:e2] + val
        case Cmp(op="=", left=Var(name=n1), right=Var(name=n2)) \
                if (n1 := reg_x.fullmatch(n1)) and (n2 := reg_x_orig.fullmatch(n2)):
            s1, e1 = map(int, n1.groups())
            s2, e2 = map(int, n2.groups())
            assert s1 == s2 and e1 == e2
            lb[s1:e1] = x[s2:e2] - eps
            ub[s1:e1] = x[s2:e2] + eps
        case _:
            raise NotImplementedError()


def construct_input_box(continuous_features: List[int], categorical_features: List[List[int]], first_clause: Formula, input_x: torch.Tensor, n_features: int) -> AbstractBox:
    bounds = [
        (-torch.nan, torch.nan) if i in continuous_features else (-0.1, 1.1)
        for i in range(n_features)
    ]
    lb, ub = zip(*bounds)
    lb, ub = torch.tensor(lb), torch.tensor(ub)
    h(first_clause, input_x, ub, lb)
    return AbstractBox(lb, ub)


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

    n_features = len(continuous_features) + sum(map(len, categorical_features))

    print(formula)
    print('x_orig:', input_x)
    print('n_features:', n_features)

    assert isinstance(parsed_formula, And)
    first_clause = parsed_formula.left
    input_box = construct_input_box(
        continuous_features, categorical_features, first_clause, input_x, n_features)
    propagate_sample(encoder, input_box)
    with gp.Env() as env:
        env.setParam("OutputFlag", 0)  # Silence the solver output
        with gp.Model("NN MILP encoding", env=env) as model:
            em = EncModel(model, n_features, continuous_features,
                          categorical_features, input_box.lb, input_box.ub)
            em.encode_formula(parsed_formula, input_x.tolist())
            model.update()
            print("n_bin", model.NumBinVars)
            output_vars = em.encode_network(encoder)
            bounds = em.compute_output_min_box(output_vars)
            output_lb, output_ub = map(torch.tensor, zip(*bounds))
            print(bounds)
    
    res = ( target_lb >= output_lb ).all() and (target_ub <= output_ub).all()
    return res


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
            result = task1(spec)  # type: ignore
        elif spec.general_info.task_type == "type2":
            result = task2(spec)  # type: ignore
        elif spec.general_info.task_type == "type3":
            result = task3(spec)  # type: ignore

        print("verified" if result else "not verified", end=' ')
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
        print(
            f"Unknown task type: {spec.general_info.type!r}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
