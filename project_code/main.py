import argparse
import sys
from pathlib import Path
import time

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

from project_code.verify_encoder import compute_min_output_box, solve_task1

from .networks import get_network
from .utils.task_parsing import Task1, Task2, Task3, Task4, parse_testcase
from .utils.formula_parsing import parse as parse_formula, And, Or, Float, Abs, Add, Sub, Var, Cmp
from sklearn.model_selection import train_test_split

from dataclasses import dataclass

import random
import re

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
    center_label = torch.argmax(classifier(center.unsqueeze(0)), dim=1).item()

    # Placeholder: real verification logic goes here.

    # In particular your task is to check whether for any latent representation z' within the box
    # defined by latent_lb and latent_ub, the classifier predicts a consistent label (i.e. the label of the center point)
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false
    return solve_task2(classifier, latent_lb, latent_ub, in_dim, label_count, center_label)

def solve_task2(classifier, latent_lb, latent_ub, in_dim, label_count, center_label):
    layer_count = len(classifier)
    
    ll = [ None ] * (layer_count + 1)
    uu = [ None ] * (layer_count + 1)
    ll[0] = latent_lb
    uu[0] = latent_ub

    nn_widths = [ None ] * (layer_count + 1)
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

    A_lb = [ None ] * (layer_count + 1)
    v_lb = [ None ] * (layer_count + 1)
    A_ub = [ None ] * (layer_count + 1)
    v_ub = [ None ] * (layer_count + 1)

    def bound_parameters(layer, in_features):
        if isinstance(layer, nn.Linear) or isinstance(layer, nn.Flatten):
            return []
        elif isinstance(layer, nn.ReLU):
            return [ nn.Parameter(torch.zeros((in_features,))) ]
        elif isinstance(layer, nn.ReLU6):
            return [ nn.Parameter(torch.zeros((in_features,))), nn.Parameter(torch.zeros((in_features,))) ]
        else:
            print("unrecognized layer", layer)
            assert False

    alphas = [ bound_parameters(layer, in_features) for layer, in_features in zip(classifier, nn_widths[:-1]) ]

    optimizer = torch.optim.Adam(sum(alphas, []), lr=1e-1)

    for iteration in range(100):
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

                ##### full right

                next_A_lb_diag[m_right] = 1.0
                next_A_ub_diag[m_right] = 1.0

                ##### full left (everything zero (is already))

                ##### wide

                next_A_lb_diag[m_wide] = alphas[layer_i][0][m_wide].clamp(0.0, 1.0)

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

                ##### full right

                next_v_lb[m_full_right] = 6.0
                next_v_ub[m_full_right] = 6.0

                ##### full left (everything zero (is already))

                ##### middle

                next_A_lb_diag[m_middle] = 1.0
                next_A_ub_diag[m_middle] = 1.0

                ##### mid right

                mid_right_lams = (six - ls) / (us - ls)
                next_A_lb_diag[m_mid_right] = mid_right_lams[m_mid_right]
                next_v_lb[m_mid_right] = ls[m_mid_right] * (1.0 - mid_right_lams[m_mid_right])

                mid_right_alphas = ub_alphas.clamp(0.0, 1.0)
                next_A_ub_diag[m_mid_right] = mid_right_alphas[m_mid_right]
                next_v_ub[m_mid_right] = 6.0 * (1.0 - mid_right_alphas[m_mid_right])

                ##### mid left

                mid_left_lams = us / (us - ls)
                next_A_ub_diag[m_mid_left] = mid_left_lams[m_mid_left]
                next_v_ub[m_mid_left] = -ls[m_mid_left] * mid_left_lams[m_mid_left]

                next_A_lb_diag[m_mid_left] = lb_alphas[m_mid_left].clamp(0.0, 1.0)

                ##### wide

                wide_max_lb_lams = six / us
                next_A_lb_diag[m_wide] = lb_alphas[m_wide].clamp_min(0.0).clamp_max(wide_max_lb_lams[m_wide])

                wide_max_ub_lams = six / (six - ls)
                wide_ub_alphas = ub_alphas.clamp_min(0.0).clamp_max(wide_max_ub_lams)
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
            lower_bound = lc + L.clamp_min(0.0) @ ll[0] + L.clamp_max(0.0) @ uu[0]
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
    input_x = torch.tensor(spec.input.input, dtype=torch.float32, device=DEVICE)

    # Placeholder: real verification logic goes here.

    # In particular your task is to check whether for any input x' within the perturbation
    # bounds specified by formula (w.r.t., input_x), the composed model classifier(encoder(x')) predicts a consistent label
    # (1) We can VERIFY that it will always return a consistent label -> return true
    # (2) We cannot verify that a consistent label will be returned -> return false

    latent_lb, latent_ub = compute_min_output_box(encoder, parsed_formula, continuous_features, categorical_features, input_x)
    assert (latent_lb <= latent_ub).all()

    center = (latent_lb + latent_ub) / 2
    center_prediction = classifier(center.unsqueeze(0))
    label_count = center_prediction.numel()
    center_label = torch.argmax(classifier(center.unsqueeze(0)), dim=1).item()

    return solve_task2(classifier, latent_lb, latent_ub, 50, label_count, center_label)

# returns x inside one of the regions for which the model prediction is much in the opposite direction of the given y
def find_adverse(x_orig, y, continuous_features, categorical_features, regions, model):
    var_count = len(continuous_features) + sum([ len(idxs) for idxs in categorical_features ])

    x = None
    lower_bounds = None
    upper_bounds = None
    categorical_options = None

    while True:
        lower_bounds = [ float('-inf') ] * var_count
        upper_bounds = [ float('+inf') ] * var_count

        def collect_lb(idx, lb):
            lower_bounds[idx] = max(lower_bounds[idx], lb)

        def collect_ub(idx, ub):
            upper_bounds[idx] = min(upper_bounds[idx], ub)

        def collect_cmp_bounds(lhs_formula, rhs_float, op):
            is_leq = (op in ['=', '<', '<='])
            is_geq = (op in ['=', '>', '>='])
            if isinstance(lhs_formula, Abs):
                assert op == '<='
                abs_from = None
                idx_start = None
                idx_end = None
                abs_inner = lhs_formula.inner
                if isinstance(abs_inner, Add):
                    x_lhs_match = re.match(r'^x\[(\d+):(\d+)\]$', abs_inner.left.name)
                    x_orig_lhs_match = re.match(r'^x_orig\[(\d+):(\d+)\]$', abs_inner.left.name)
                    x_rhs_match = re.match(r'^x\[(\d+):(\d+)\]$', abs_inner.right.name)
                    x_orig_rhs_match = re.match(r'^x_orig\[(\d+):(\d+)\]$', abs_inner.right.name)
                    if x_lhs_match and x_orig_rhs_match:
                        idx_start = int(x_lhs_match.group(1))
                        idx_end = int(x_lhs_match.group(2))
                        abs_from = -x_orig[int(x_orig_rhs_match.group(1)):int(x_orig_rhs_match.group(2))]
                    elif x_rhs_match and x_orig_lhs_match:
                        idx_start = int(x_rhs_match.group(1))
                        idx_end = int(x_rhs_match.group(2))
                        abs_from = -x_orig[int(x_orig_lhs_match.group(1)):int(x_orig_lhs_match.group(2))]
                    else:
                        assert False
                elif isinstance(abs_inner, Sub):
                    x_lhs_match = re.match(r'^x\[(\d+):(\d+)\]$', abs_inner.left.name)
                    x_orig_lhs_match = re.match(r'^x_orig\[(\d+):(\d+)\]$', abs_inner.left.name)
                    x_rhs_match = re.match(r'^x\[(\d+):(\d+)\]$', abs_inner.right.name)
                    x_orig_rhs_match = re.match(r'^x_orig\[(\d+):(\d+)\]$', abs_inner.right.name)
                    if x_lhs_match and x_orig_rhs_match:
                        idx_start = int(x_lhs_match.group(1))
                        idx_end = int(x_lhs_match.group(2))
                        abs_from = x_orig[int(x_orig_rhs_match.group(1)):int(x_orig_rhs_match.group(2))]
                    elif x_rhs_match and x_orig_lhs_match:
                        idx_start = int(x_rhs_match.group(1))
                        idx_end = int(x_rhs_match.group(2))
                        abs_from = x_orig[int(x_orig_lhs_match.group(1)):int(x_orig_lhs_match.group(2))]
                    else:
                        assert False
                elif isinstance(abs_inner, Var):
                    x_match = re.match(r'^x\[(\d+):(\d+)\]$', abs_inner.name)
                    assert x_match
                    idx_start = int(x_match.group(1))
                    idx_end = int(x_match.group(2))
                    abs_from = torch.zeros((idx_end - idx_start,))
                else:
                    raise Exception(f"unexpected formula constructor inside of Abs! {lhs_formula.inner}")
                for i in range(idx_start, idx_end):
                    collect_lb(i, abs_from[i - idx_start] - rhs_float)
                    collect_ub(i, abs_from[i - idx_start] + rhs_float)
            elif isinstance(lhs_formula, Var):
                x_match = re.match(r'^x\[(\d+):(\d+)\]$', lhs_formula.name)
                assert x_match
                for i in range(int(x_match.group(1)), int(x_match.group(2))):
                    if is_leq:
                        collect_ub(i, rhs_float)
                    if is_geq:
                        collect_lb(i, rhs_float)
            else:
                raise Exception(f"unexpected formula constructor on one side of compare! {lhs_formula}")

        def collect_bounds(formula):
            if isinstance(formula, And):
                collect_bounds(formula.left)
                collect_bounds(formula.right)
            elif isinstance(formula, Cmp):
                if isinstance(formula.left, Var) and isinstance(formula.right, Var):
                    assert formula.op == '='
                    x_lhs_match = re.match(r'^x\[(\d+):(\d+)\]$', formula.left.name)
                    x_orig_lhs_match = re.match(r'^x_orig\[(\d+):(\d+)\]$', formula.left.name)
                    x_rhs_match = re.match(r'^x\[(\d+):(\d+)\]$', formula.right.name)
                    x_orig_rhs_match = re.match(r'^x_orig\[(\d+):(\d+)\]$', formula.right.name)
                    x_match = None
                    x_orig_match = None
                    if x_lhs_match and x_orig_rhs_match:
                        x_match = x_lhs_match
                        x_orig_match = x_orig_rhs_match
                    elif x_rhs_match and x_orig_lhs_match:
                        x_match = x_rhs_match
                        x_orig_match = x_orig_lhs_match
                    else:
                        assert False
                    for i in range(int(x_match.group(1)), int(x_match.group(2))):
                        x_orig_val = x_orig[i - int(x_match.group(1)) + int(x_orig_match.group(1))]
                        collect_lb(i, x_orig_val)
                        collect_ub(i, x_orig_val)
                elif isinstance(formula.left, Float):
                    collect_cmp_bounds(formula.right, formula.left.value, formula.op.replace('<', 'T').replace('>', '<').replace('T', '>'))
                elif isinstance(formula.right, Float):
                    collect_cmp_bounds(formula.left, formula.right.value, formula.op)
                else:
                    raise Exception(f"comparison where both sides are non-constants! {formula}")
            else:
                raise Exception(f"unexpected formula constructor! {formula}")

        assert len(regions) > 0

        collect_bounds(random.choice(regions))

        x = torch.zeros((var_count,))

        region_impossible = False

        for i in continuous_features:
            if lower_bounds[i] > upper_bounds[i]:
                region_impossible = True
                break
            x[i] = random.uniform(lower_bounds[i], upper_bounds[i])

        if region_impossible:
            continue

        categorical_options = [ [] for _ in range(len(categorical_features)) ]

        for i, categ in enumerate(categorical_features):
            for option in categ:
                possible = lower_bounds[option] <= 1.0 and upper_bounds[option] >= 1.0
                for j in categ:
                    if j != option and (lower_bounds[j] > 0.0 or upper_bounds[j] < 0.0):
                        possible = False
                        break
                if possible:
                    categorical_options[i].append(option)

        for options in categorical_options:
            if len(options) == 0:
                region_impossible = True
                break
            x[random.choice(options)] = 1.0

        if region_impossible:
            continue

        break

    def minus_loss(x):
        return -nn.CrossEntropyLoss()(model(x.unsqueeze(0)), y.unsqueeze(0))

    x = x.clone().detach().requires_grad_(True)
    x = nn.Parameter(x)

    opt = torch.optim.Adam([x], lr=1e-2)
    step_count = 2
    for _ in range(step_count):
        opt.zero_grad()

        mloss = minus_loss(x)
        mloss.backward()

        old_x = x.clone().detach()

        opt.step()

        with torch.no_grad():
            for i in sum(categorical_features, []):
                x[i] = old_x[i]
            for i in continuous_features:
                x[i] = torch.clamp(x[i], min=lower_bounds[i], max=upper_bounds[i])
            for options in categorical_options:
                new_x = x.clone()
                for o in options:
                    new_x[o] = 0.0
                best_minus_loss = float('+inf')
                best_o = None
                for o in options:
                    new_x[o] = 1.0
                    mloss = minus_loss(new_x)
                    if mloss < best_minus_loss:
                        best_minus_loss = mloss
                        best_o = o
                    new_x[o] = 0.0
                new_x[best_o] = 1.0
                x = new_x
    return x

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
    classifier = get_network(
        spec.classifier.descriptor,
        in_dim=50,
        num_class=2,
        weight_path=spec.classifier.weight_path,
        device=DEVICE,
    )
    full_model = nn.Sequential(
        base_model,
        classifier
    )

    formula = spec.general_info.formula
    formula = parse_formula(formula)
    base_accuracy_clean = spec.general_info.base_accuracy_clean
    base_accuracy_adv = spec.general_info.base_accuracy_adv
    target_accuracy_clean = spec.general_info.target_accuracy_clean
    target_accuracy_adv = spec.general_info.target_accuracy_adv
    print("base_accuracy_clean", base_accuracy_clean)
    print("base_accuracy_adv", base_accuracy_adv)
    print("target_accuracy_clean", target_accuracy_clean)
    print("target_accuracy_adv", target_accuracy_adv)

    data = np.load(spec.input.dataset_path)
    X, y = data["X"], data["y"]
    X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=0.2,
            shuffle=True,
            random_state=42
    )

    print(f"Loaded dataset from {spec.input.dataset_path} with {len(X)} samples.")

    print("continuous_features", continuous_features)
    print("categorical_features", categorical_features)
    
    """
    def print_conjuncts(formula):
        if isinstance(formula, And):
            print_conjuncts(formula.left)
            print_conjuncts(formula.right)
        else:
            print(formula)

    def print_disjuncts(formula):
        if isinstance(formula, Or):
            print_disjuncts(formula.left)
            print_disjuncts(formula.right)
        else:
            print("D...")
            print_conjuncts(formula)

    print_conjuncts(formula.left)
    print("-----")
    print_disjuncts(formula.right)
    """
    
    right_disjuncts = []
    def collect_dijuncts(formula):
        if isinstance(formula, Or):
            collect_dijuncts(formula.left)
            collect_dijuncts(formula.right)
        else:
            right_disjuncts.append(formula)

    collect_dijuncts(formula.right)

    regions = [ And(left=formula.left, right=disjunct) for disjunct in right_disjuncts ]
    print("regions:")
    for region in regions:
        print(region)

    epochs = 300

    X_train = torch.tensor(X_train)
    y_train = torch.tensor(y_train)


    opt = torch.optim.Adam(base_model.parameters(), lr=1e-4)
    for epoch in range(epochs):
        if epoch % 3 == 0:
            if epoch < 600000:
                #X_adv_train = torch.stack([ find_adverse(X_train[i], y_train[i], continuous_features, categorical_features, regions, full_model) for i in range(X_train.shape[0]) ], dim=0)
                X_adv_train = X_train
                y_train_acc = y_train
            else:
                new_X_adv_train = torch.stack([ find_adverse(X_train[i], y_train[i], continuous_features, categorical_features, regions, full_model) for i in range(X_train.shape[0]) ], dim=0)
                X_adv_train = torch.cat([ X_adv_train, new_X_adv_train ], dim=0)
                y_train_acc = torch.cat([ y_train_acc, y_train ], dim=0)
                #X_adv_train = torch.cat([ new_X_adv_train ], dim=0)
                #y_train_acc = torch.cat([ y_train ], dim=0)

        train_ds = TensorDataset(
                torch.tensor(X_adv_train),
                torch.tensor(y_train_acc)
        )
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

        loss_sum = 0.0
        data_point_count = 0
        for X_batch, y_batch in train_loader:
            X_adv_batch = torch.stack([ find_adverse(X_batch[i], y_batch[i], continuous_features, categorical_features, regions, full_model) for i in range(X_batch.shape[0]) ], dim=0)

            loss = nn.CrossEntropyLoss()(full_model(X_adv_batch), y_batch.long()) + nn.CrossEntropyLoss()(full_model(X_batch), y_batch.long())
            #loss = nn.CrossEntropyLoss()(full_model(X_adv_batch), y_batch.long())
            #loss = nn.CrossEntropyLoss()(full_model(X_batch), y_batch.long())
            opt.zero_grad()
            loss.backward()
            opt.step()

            data_points = X_batch.shape[0]
            loss_sum += loss * data_points
            data_point_count += data_points
        print(f"epoch {epoch}: average_loss = {loss_sum / data_point_count}")


        # validation info

        val_ds = TensorDataset(
                torch.tensor(X_val),
                torch.tensor(y_val)
        )
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=True)

        loss_sum = 0.0
        data_point_count = 0
        adv_correct_count = 0
        clean_correct_count = 0
        for X_batch, y_batch in val_loader:
            X_adv_batch = torch.stack([ find_adverse(X_batch[i], y_batch[i], continuous_features, categorical_features, regions, full_model) for i in range(X_batch.shape[0]) ], dim=0)

            adv_y_predicted = full_model(X_adv_batch)
            clean_y_predicted = full_model(X_batch)
            adv_loss = nn.CrossEntropyLoss()(adv_y_predicted, y_batch.long())

            data_points = X_batch.shape[0]
            loss_sum += adv_loss * data_points
            adv_correct_count += (adv_y_predicted.argmax(dim=1) == y_batch).sum()
            clean_correct_count += (clean_y_predicted.argmax(dim=1) == y_batch).sum()
            data_point_count += data_points
        adv_accuracy = adv_correct_count / data_point_count
        clean_accuracy = clean_correct_count / data_point_count
        print(f"epoch {epoch} -- VALIDATION: average_loss validation = {loss_sum / data_point_count}; adv. accuracy = {adv_accuracy}; clean accuracy = {clean_accuracy}")
        if adv_accuracy > target_accuracy_adv and clean_accuracy > target_accuracy_clean:
            print("DONE!")
            break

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
