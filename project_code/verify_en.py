import re
from typing import List, Optional
import torch
import torch.nn as nn
import gurobipy as gp
from gurobipy import GRB

from project_code.utils.formula_parsing import Abs, Add, And, Cmp, Div, Float, Formula, Mul, Neg, Or, Sub, Var
import torch


reg_x = re.compile(r'x\[(\d+):(\d+)]')
reg_x_orig = re.compile(r'x_orig\[(\d+):(\d+)]')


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
                        self.model.addGenConstrIndicator(b, True, l <= r)
                    elif op == ">=":
                        self.model.addGenConstrIndicator(b, True, l >= r)
                    elif op in ("=", "=="):
                        self.model.addGenConstrIndicator(b, True, l == r)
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
            case Cmp(op="<=", left=Abs(inner=Sub(left=Var(name=n1), right=Var(name=n2))), right=Float(val))\
                    if (n1 := reg_x.fullmatch(n1)) and (n2 := reg_x_orig.fullmatch(n2)):
                start1, end1 = map(int, n1.groups())
                start2, end2 = map(int, n2.groups())
                assert start1 == start2 and end1 == end2
                for i in range(start1, end1):
                    self.model.addLConstr(
                        (self.vars[i] - x_orig[i]) <= val, str(f))
                    self.model.addLConstr(-(self.vars[i] -
                                          x_orig[i]) <= val, str(f))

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

    # def encode_1st_clause(self, f: Formula, x_orig: list[float]):
    #     """Encode the first clause of the formula into Gurobi constraints."""
    #     self.encode_formula(f, x_orig)

    # def encode_2nd_clause(self, f: Formula):
    #     pass

    # def encode_input_region(self, f: Formula):
    #     pass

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
        new_vars = []
        lb: torch.Tensor = relu6.input_lb
        ub: torch.Tensor = relu6.input_ub
        for i, inp in enumerate(input_vars):
            # ReLU6 output in [0, 6]
            out_i = self.model.addVar(
                lb=0.0, ub=relu6.ub[i].item(), name=f'rel6_{k}_{i}')
            a = self.model.addVar(
                vtype=GRB.BINARY, name=f'rel6_bin1_{k}_{i}')  # active if x > 0
            b = self.model.addVar(
                vtype=GRB.BINARY, name=f'rel6_bin2_{k}_{i}')  # active if x < 6
            # ensure only one saturation region
            self.model.addConstr(a + b >= 1, f'rel6_{k}_{i}__exclusive')

            # when x <= 0  -> out = 0
            self.model.addConstr(out_i >= 0.0)
            self.model.addConstr(
                out_i <= inp - lb[i].item() * (1 - a), f'rel6_{k}_{i}__0')
            self.model.addConstr(out_i >= inp, f'rel6_{k}_{i}__1')

            # when x >= 6 -> out = 6
            self.model.addConstr(out_i <= 6.0)
            self.model.addConstr(out_i <= 6.0 * b + (1 - b) *
                                 (inp - 6.0), f'rel6_{k}_{i}__2')
            self.model.addConstr(out_i >= 6.0 * (1 - b), f'rel6_{k}_{i}__3')

            new_vars.append(out_i)
            self.model.update()
            print("n_bin", self.model.NumBinVars)
            continue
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

    def compute_output_min_box(self, output_vars: list[gp.Var]):
        bounds = []
        for var in output_vars:
            # minimize
            self.model.write('my_model.lp')
            self.model.setObjective(var, GRB.MINIMIZE)
            self.model.update()
            self.model.optimize()
            self.model.write('my_model.lp')
            lb = var.X if self.model.status == GRB.OPTIMAL else None
            if self.model.status == GRB.INFEASIBLE:
                self.model.computeIIS()
                self.model.write("model.ilp")
                self.model.write("model.mps")
                print("Model is infeasible. Computing IIS...")
            # maximize
            self.model.setObjective(var, GRB.MAXIMIZE)
            self.model.optimize()
            ub = var.X if self.model.status == GRB.OPTIMAL else None

            bounds.append((lb, ub))
        return bounds
