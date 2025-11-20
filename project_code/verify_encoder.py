from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from typing import List, Optional
import torch
import torch.nn as nn
import gurobipy as gp
from gurobipy import GRB
from tqdm import tqdm

from project_code.box import AbstractBox, propagate_sample
from project_code.utils.formula_parsing import Abs, Add, And, Cmp, Float, Formula, Neg, Or, Sub, Var
import torch


reg_x = re.compile(r'x\[(\d+):(\d+)]')
reg_x_orig = re.compile(r'x_orig\[(\d+):(\d+)]')
EPS = 1e-6


def construct_input_box(continuous_features: List[int], categorical_features: List[List[int]], first_clause: Formula, input_x: torch.Tensor, n_features: int) -> AbstractBox:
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
            case Cmp(op=op, left=Var(name=n), right=Float(val)) if (n := reg_x.fullmatch(n)) and op in ['<=', '<']:
                s, e = map(int, n.groups())
                ub[s:e] = val - EPS * int(op == "<")
            case Cmp(op=op, left=Var(name=n), right=Float(val)) if (n := reg_x.fullmatch(n)) and op in ['>=', '>']:
                s, e = map(int, n.groups())
                lb[s:e] = val + EPS * int(op == '>')
            case Cmp(op="=", left=Var(name=n1), right=Var(name=n2)) \
                    if (n1 := reg_x.fullmatch(n1)) and (n2 := reg_x_orig.fullmatch(n2)):
                s1, e1 = map(int, n1.groups())
                s2, e2 = map(int, n2.groups())
                assert s1 == s2 and e1 == e2
                lb[s1:e1] = x[s2:e2]
                ub[s1:e1] = x[s2:e2]
            case _:
                raise NotImplementedError()
    bounds = [
        (-torch.inf, torch.inf) if i in continuous_features else (0., 1.)
        for i in range(n_features)
    ]
    lb, ub = zip(*bounds)
    lb, ub = torch.tensor(lb), torch.tensor(ub)
    h(first_clause, input_x, ub, lb)
    return AbstractBox(lb, ub)


def elementwise_op(l, r, op):
    """Apply an operation element-wise to lists/scalars."""
    if isinstance(l, list) and isinstance(r, list):
        if len(l) != len(r):
            raise ValueError("Length mismatch in elementwise operation")
        return [op(a, b) for a, b in zip(l, r)]
    elif isinstance(l, list):
        return [op(a, r) for a in l]
    elif isinstance(r, list):
        return [op(l, b) for b in r]
    else:
        return op(l, r)


class EncModel:
    def __init__(self, model: gp.Model, n_feaures: int, continuous_features: List[int], categorical_features: List[List[int]],
                 lb: torch.Tensor, ub: torch.Tensor):
        self.n_bin_vars = 0
        self.model = model
        vars: List[Optional[gp.Var]] = [None] * n_feaures
        for i in continuous_features:
            vars[i] = (model.addVar(
                name=f'x_{i}', lb=lb[i].item(), ub=ub[i].item(), vtype=GRB.CONTINUOUS))
        for ids in categorical_features:
            summed_vars = gp.LinExpr()
            for i in ids:
                new_var = model.addVar(name=f'x_{i}', vtype=GRB.BINARY)
                summed_vars += new_var
                vars[i] = new_var
            model.addConstr(summed_vars == 1)
        assert all(x is not None for x in vars)
        self.vars: List[gp.Var] = vars  # type: ignore

    # def _linf_bound(self, b: gp.Var, x_orig: gp.MVar, x: gp.MVar, idxs: slice, r: float):
    #     self.model.addGenConstrIndicator(
    #         b, True, (x[idxs] - x_orig[idxs]).abs().max() <= r)

    # def _eq_slice(self, b: gp.Var, x_orig: gp.MVar, x: gp.MVar, idxs: slice):
    #     self.model.addGenConstrIndicator(b, True, x[idxs] == x_orig[idxs])

    def _eval_aexpr(self, expr, x_orig: List[float]) -> gp.LinExpr | List[gp.Var | gp.LinExpr]:
        """Recursively convert arithmetic expressions to Gurobi variables or lists of variables."""
        match expr:
            case Float(value):
                return gp.LinExpr(value)
            case Var(name):
                if n := reg_x.fullmatch(name):
                    start, end = map(int, n.groups())
                    return [self.vars[i] for i in range(start, end)]
                elif n := reg_x_orig.fullmatch(name):
                    start, end = map(int, n.groups())
                    return [gp.LinExpr(v) for v in x_orig[start:end]]
                else:
                    raise ValueError(f"Unexpected variable name: {name}")
            case Add(left, right):
                l = self._eval_aexpr(left, x_orig)
                r = self._eval_aexpr(right, x_orig)
                return elementwise_op(l, r, lambda a, b: a + b)
            case Sub(left, right):
                l = self._eval_aexpr(left, x_orig)
                r = self._eval_aexpr(right, x_orig)
                return elementwise_op(l, r, lambda a, b: a - b)
            case Neg(inner):
                v = self._eval_aexpr(inner, x_orig)
                if isinstance(v, gp.LinExpr):
                    return -v
                return [-x for x in v]
            case Abs(inner):
                v = self._eval_aexpr(inner, x_orig)
                assert isinstance(v, List)
                abs_vars = []
                for i, x in enumerate(v):
                    abs_var = self.model.addVar(
                        lb=0.0, name=f"abs_{inner}_{i}")
                    self.model.addConstr(abs_var >= x)
                    self.model.addConstr(abs_var >= -x)
                    abs_vars.append(abs_var)
                return abs_vars
            case _:
                raise NotImplementedError(
                    f"Unsupported AExpr type: {type(expr)}")
        raise Exception

    def _encode_formula_with_indicator(self, f: Formula, b: gp.Var, x_orig: list[float]):
        """Encode a subformula so that it only applies if indicator b == 1."""
        match f:
            case And(left, right):
                self._encode_formula_with_indicator(left, b, x_orig)
                self._encode_formula_with_indicator(right, b, x_orig)
            case Cmp(op, left, right):
                lhs = self._eval_aexpr(left, x_orig)
                rhs = self._eval_aexpr(right, x_orig)
                if not isinstance(lhs, list):
                    lhs = [lhs]
                if not isinstance(rhs, list):
                    rhs = [rhs]
                for l, r in zip(lhs, rhs):
                    if op == "<=":
                        self.model.addGenConstrIndicator(b, True, l <= r) # type: ignore
                    elif op == ">=":
                        self.model.addGenConstrIndicator(b, True, l >= r) # type: ignore
                    elif op == "<":
                        self.model.addGenConstrIndicator(b, True, l <= r - EPS) # type: ignore
                    elif op == ">":
                        self.model.addGenConstrIndicator(b, True, l >= r + EPS) # type: ignore
                    elif op in ("=", "=="):
                        self.model.addGenConstrIndicator(b, True, l == r) # type: ignore
                    else:
                        raise NotImplementedError(
                            f"Unsupported comparison {op}")
            case _:
                raise NotImplementedError(
                    f"Unsupported formula type under indicator: {type(f)}")

    def encode_formula(self, f: Formula, x_orig: List[float]):
        def recursive_or(f: Formula) -> List[Formula]:
            match f:
                case Or(l, r):
                    return recursive_or(l) + recursive_or(r)
                case _:
                    return [f]

        """Recursively encode Boolean formulas into Gurobi."""
        match f:
            case Or():
                disjuncts = recursive_or(f)
                bs = [self.model.addVar(
                    vtype=GRB.BINARY, name=f"or_{i}") for i in range(len(disjuncts))]
                # At least one must be true
                self.model.addConstr(sum(bs, start=gp.LinExpr()) >= 1)

                # Encode each formula under indicator b[i]
                for d, b in zip(disjuncts, bs):
                    self._encode_formula_with_indicator(d, b, x_orig)
            case And(left, right):
                self.encode_formula(left, x_orig)
                self.encode_formula(right, x_orig)
            case Cmp(op=op, left=Abs(inner=Sub(left=Var(name=n1), right=Var(name=n2))), right=Float(val))\
                    if (n1 := reg_x.fullmatch(n1)) and (n2 := reg_x_orig.fullmatch(n2)) and op in ["<=", "<"]:
                start1, end1 = map(int, n1.groups())
                start2, end2 = map(int, n2.groups())
                assert start1 == start2 and end1 == end2
                eps = EPS if op == "<" else 0
                for i in range(start1, end1):
                    self.model.addLConstr(
                        (self.vars[i] - x_orig[i]) <= val - eps, str(f))
                    self.model.addLConstr(-(self.vars[i] -
                                          x_orig[i]) <= val - eps, str(f))

            case Cmp(op, left, right):
                lhs = self._eval_aexpr(left, x_orig)
                rhs = self._eval_aexpr(right, x_orig)

                # Ensure both sides are lists of same length
                if not isinstance(lhs, list):
                    lhs = [lhs]
                if not isinstance(rhs, list):
                    rhs = [rhs]
                if len(lhs) != len(rhs) and len(lhs) != 1 and len(rhs) != 1:
                    raise ValueError("Mismatched dimensions in comparison")

                for i, (l, r) in enumerate(zip(lhs * len(rhs) if len(lhs) == 1 else lhs,
                                               rhs * len(lhs) if len(rhs) == 1 else rhs)):
                    if op == "<=":
                        self.model.addConstr(l <= r)
                    elif op == ">=":
                        self.model.addConstr(l >= r)
                    elif op in ("=", "=="):
                        self.model.addConstr(l == r, str(f))
                    else:
                        raise NotImplementedError(
                            f"Unsupported formula type: {type(f)}")
            case _:
                raise NotImplementedError(
                    f"Unsupported formula type: {type(f)}")

    def propagate_linear(self, k: int, fc: nn.Linear, input_vars: List[gp.Var]) -> List[gp.Var]:
        W = fc.weight.detach().numpy()
        b = fc.bias.detach().numpy() if fc.bias is not None else None
        lb: torch.Tensor = fc.lb
        ub: torch.Tensor = fc.ub

        new_vars = []
        for j in range(fc.out_features):
            expr = gp.LinExpr()
            for i in range(fc.in_features):
                expr.addTerms(W[j][i], input_vars[i])
            if b is not None:
                expr.addConstant(b[j])

            v = self.model.addVar(
                lb=lb[j].item(), ub=ub[j].item(), name=f'lin_{k}_{j}')
            self.model.addConstr(v <= expr, f'W_{j}*lay_{k-1} = {v}')
            self.model.addConstr(v >= expr, f'W_{j}*lay_{k-1} = {v}')
            new_vars.append(v)
        return new_vars

    def propagate_relu(self, k: int, relu: nn.ReLU, input_vars: List[gp.Var]) -> List[gp.Var]:
        new_vars = []
        lb: torch.Tensor = relu.input_lb
        ub: torch.Tensor = relu.input_ub
        for i, x in enumerate(input_vars):
            y = self.model.addVar(vtype=GRB.CONTINUOUS,
                                  lb=0.0, ub=relu.ub[i].item(), name=f'rel_{k}_{i}')
            if lb[i] == 0:
                self.model.addConstr(y == x)
            else:
                a = self.model.addVar(
                    vtype=GRB.BINARY, name=f'rel_bin_{k}_{i}')
                self.model.addConstr(
                    y <= x - lb[i].item() * (1 - a), f'rel_{k}_{i}__0')
                self.model.addConstr(y >= x, f'rel_{k}_{i}__1')
                self.model.addConstr(y <= ub[i].item() * a, f'rel_{k}_{i}__2')
                new_vars.append(y)
        return new_vars

    def propagate_relu6(self, k: int, relu6: nn.ReLU6, input_vars: List[gp.Var]) -> List[gp.Var]:
        """
        Propagates ReLU6 constraints using the decomposition:
        ReLU6(x) = ReLU(x) - ReLU(x - 6)
        """
        new_vars = []
        lb: torch.Tensor = relu6.input_lb
        ub: torch.Tensor = relu6.input_ub

        for i, x in enumerate(input_vars):
            l = lb[i].item()
            u = ub[i].item()

            # 1. Define the final output variable y = ReLU6(x)
            # Its bounds are [min(max(0, l), 6), min(max(0, u), 6)]
            y_lb = min(max(0.0, l), 6.0)
            y_ub = min(max(0.0, u), 6.0)
            y = self.model.addVar(vtype=GRB.CONTINUOUS,
                                  lb=y_lb, ub=y_ub, name=f'rel6_{k}_{i}')
            new_vars.append(y)

            # 2. Define intermediate variable y1 = ReLU(x)
            # Input to this ReLU is x with bounds [l, u]
            y1_lb = max(0.0, l)
            y1_ub = max(0.0, u)
            y1 = self.model.addVar(vtype=GRB.CONTINUOUS,
                                   lb=y1_lb, ub=y1_ub, name=f'rel6_{k}_{i}_y1')

            if u <= 0:
                # Stable case: x <= 0, so ReLU(x) = 0
                self.model.addConstr(y1 == 0.0, f'rel6_{k}_{i}__y1_stable_neg')
            elif l >= 0:
                # Stable case: x >= 0, so ReLU(x) = x
                self.model.addConstr(y1 == x, f'rel6_{k}_{i}__y1_stable_pos')
            else:
                # Unstable case: l < 0 < u. Use the standard ReLU MILP formulation.
                a1 = self.model.addVar(
                    vtype=GRB.BINARY, name=f'rel6_bin1_{k}_{i}')
                # y1 >= 0 (from lb)
                self.model.addConstr(y1 >= x, f'rel6_{k}_{i}__y1_1')
                self.model.addConstr(y1 <= u * a1, f'rel6_{k}_{i}__y1_2')
                self.model.addConstr(
                    y1 <= x - l * (1 - a1), f'rel6_{k}_{i}__y1_3')

            # 3. Define intermediate variable y2 = ReLU(x - 6)
            # Input to this ReLU is x' = (x - 6) with bounds [l-6, u-6]
            l_prime = l - 6.0
            u_prime = u - 6.0

            y2_lb = max(0.0, l_prime)
            y2_ub = max(0.0, u_prime)
            y2 = self.model.addVar(vtype=GRB.CONTINUOUS,
                                   lb=y2_lb, ub=y2_ub, name=f'rel6_{k}_{i}_y2')

            if u_prime <= 0:  # (i.e., u <= 6)
                # Stable case: (x - 6) <= 0, so ReLU(x - 6) = 0
                self.model.addConstr(y2 == 0.0, f'rel6_{k}_{i}__y2_stable_neg')
            elif l_prime >= 0:  # (i.e., l >= 6)
                # Stable case: (x - 6) >= 0, so ReLU(x - 6) = x - 6
                self.model.addConstr(
                    y2 == x - 6.0, f'rel6_{k}_{i}__y2_stable_pos')
            else:
                # Unstable case: l < 6 < u. Use the standard ReLU MILP formulation.
                a2 = self.model.addVar(
                    vtype=GRB.BINARY, name=f'rel6_bin2_{k}_{i}')
                x_minus_6 = x - 6.0
                # y2 >= 0 (from lb)
                self.model.addConstr(y2 >= x_minus_6, f'rel6_{k}_{i}__y2_1')
                self.model.addConstr(y2 <= u_prime * a2, f'rel6_{k}_{i}__y2_2')
                self.model.addConstr(y2 <= x_minus_6 - l_prime *
                                     (1 - a2), f'rel6_{k}_{i}__y2_3')

            # 4. Link the components: y = y1 - y2
            self.model.addConstr(y == y1 - y2, f'rel6_{k}_{i}__output')

        return new_vars

    def encode_network(self, net: nn.Sequential):
        input_vars = self.vars
        for k, layer in enumerate(net, 1):
            match layer:
                case nn.Linear():
                    input_vars = self.propagate_linear(k, layer, input_vars)
                case nn.ReLU():
                    input_vars = self.propagate_relu(k, layer, input_vars)
                case nn.ReLU6():
                    input_vars = self.propagate_relu6(k, layer, input_vars)
        return input_vars

    def compute_output_min_box2(self, output_vars: list[gp.Var]):
        bounds = []
        for var in tqdm(output_vars, desc="Computing output bounds"):
            # start_time = time.time()

            # ---- Minimize ----
            self.model.setObjective(var, GRB.MINIMIZE)
            self.model.optimize()
            if self.model.status == GRB.OPTIMAL:
                lb = var.X
            elif self.model.status == GRB.INFEASIBLE:
                print(f"[WARN] Infeasible (min) for {var.VarName}")
                self.model.computeIIS()
                self.model.write(f"{var.VarName}_infeasible.ilp")
                lb = None
            else:
                lb = None

            # ---- Warm start for next solve ----
            for v in self.model.getVars():
                if v.X is not None:
                    v.start = v.X # type: ignore

            # ---- Maximize ----
            self.model.setObjective(var, GRB.MAXIMIZE)
            self.model.optimize()
            if self.model.status == GRB.OPTIMAL:
                ub = var.X
            elif self.model.status == GRB.INFEASIBLE:
                print(f"[WARN] Infeasible (max) for {var.VarName}")
                self.model.computeIIS()
                self.model.write(f"{var.VarName}_infeasible.ilp")
                ub = None
            else:
                ub = None

            # elapsed = time.time() - start_time
            bounds.append((lb, ub))
            # print(f"[{var.VarName}] Done in {elapsed:.3f}s  →  [{lb}, {ub}]")

        return bounds

    def compute_output_min_box(self, output_vars: list[gp.Var], max_workers: int = 8):
        """
        Computes (min, max) bounds for each output variable in parallel using Gurobi.
        Each thread uses a clone of the base model.
        """

        def optimize_bound(base_model: gp.Model, var_name: str):
            """Optimize min and max for a single variable."""
            # Make a copy of the model for thread safety
            m = base_model.copy()
            v = m.getVarByName(var_name)
            assert v is not None

            # minimize
            m.setObjective(v, GRB.MINIMIZE)
            m.optimize()
            lb = v.X if m.status == GRB.OPTIMAL else None

            # maximize
            m.setObjective(v, GRB.MAXIMIZE)
            m.optimize()
            ub = v.X if m.status == GRB.OPTIMAL else None

            return (var_name, lb, ub)

        # Prepare base model — no changes during threads
        self.model.update()

        var_names = [v.VarName for v in output_vars]
        bounds = {}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(optimize_bound, self.model, name)
                       for name in var_names]
            for f in as_completed(futures):
                name, lb, ub = f.result()
                bounds[name] = (lb, ub)

        # Return results in same order
        return [bounds[name] for name in var_names]


def compute_min_output_box(encoder, parsed_formula, continuous_features, categorical_features, input_x):
    assert isinstance(parsed_formula, And)
    n_features = len(continuous_features) + sum(map(len, categorical_features))
    first_clause = parsed_formula.left
    input_box = construct_input_box(
        continuous_features, categorical_features, first_clause, input_x, n_features)
    propagate_sample(encoder, input_box)
    with gp.Env() as env:
        env.setParam("OutputFlag", 0)  # Silence the solver output
        env.setParam("Threads", 0)
        with gp.Model("NN MILP encoding", env=env) as model:
            em = EncModel(model, n_features, continuous_features,
                          categorical_features, input_box.lb, input_box.ub)
            em.encode_formula(parsed_formula, input_x.tolist())
            output_vars = em.encode_network(encoder)
            model.update()
            print("n_bin", model.NumBinVars)
            bounds = em.compute_output_min_box(output_vars)
            output_lb, output_ub = map(torch.tensor, zip(*bounds))
            return output_lb, output_ub

def solve_task1(encoder, parsed_formula, continuous_features, categorical_features, input_x, target_lb, target_ub):
    output_lb, output_ub = compute_min_output_box(encoder, parsed_formula, continuous_features, categorical_features, input_x)
    res = (target_lb >= output_lb).all().item() and (
        target_ub <= output_ub).all().item()
    return res
