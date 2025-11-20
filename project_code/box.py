import torch
import torch.nn as nn


class AbstractBox:

    def __init__(self, lb: torch.Tensor, ub: torch.Tensor):
        assert lb.shape == ub.shape
        assert (lb > ub).sum() == 0
        self.lb = lb
        self.ub = ub

    @staticmethod
    def construct_initial_box(x: torch.Tensor, eps: float) -> 'AbstractBox':
        lb = x - eps
        lb.clamp_(min=0, max=1)

        ub = x + eps
        ub.clamp_(min=0, max=1)

        return AbstractBox(lb, ub)

    def propagate_linear(self, fc: nn.Linear) -> 'AbstractBox':
        assert self.lb.shape == self.ub.shape
        center = (self.lb + self.ub) / 2
        eps = (self.ub - self.lb) / 2  # width

        center_out = center@fc.weight.t()
        if fc.bias is not None:
            center_out = center_out + fc.bias
        eps_out = eps@fc.weight.abs().t()
        lb = center_out - eps_out
        ub = center_out + eps_out
        return AbstractBox(lb, ub)

    def propagate_relu(self, relu: nn.ReLU) -> 'AbstractBox':
        lb = relu(self.lb)
        ub = relu(self.ub)
        return AbstractBox(lb, ub)

    def propagate_relu6(self, relu6: nn.ReLU6) -> 'AbstractBox':
        # TODO: is this correct?
        lb = relu6(self.lb)
        ub = relu6(self.ub)
        return AbstractBox(lb, ub)

    def check_postcondition(self, y) -> bool:
        target = y.item()
        target_lb = self.lb[0][target].item()
        for i in range(self.ub.shape[-1]):
            if i != target and self.ub[0][i] >= target_lb:
                return False
        return True

    def intersect(self, other: 'AbstractBox') -> 'AbstractBox':
        assert self.lb.shape == other.lb.shape and self.ub.shape == other.ub.shape
        lb = torch.max(self.lb, other.lb)
        ub = torch.min(self.ub, other.ub)
        if (lb > ub).any():
            raise ValueError("Intersection is empty (no overlapping region between boxes).")
        return AbstractBox(lb, ub)


def propagate_sample(model, box: AbstractBox) -> AbstractBox:
    for _, layer in enumerate(model):
        layer.input_lb = box.lb
        layer.input_ub = box.ub
        if isinstance(layer, nn.Linear):
            box = box.propagate_linear(layer)
        elif isinstance(layer, nn.ReLU):
            box = box.propagate_relu(layer)
        elif isinstance(layer, nn.ReLU6):
            box = box.propagate_relu6(layer)
        elif isinstance(layer, nn.Flatten):
            pass
        else:
            raise NotImplementedError(f'Unsupported layer type: {type(layer)}')
        print("lb:", box.lb)
        print("ub:", box.ub)
        layer.lb = box.lb
        layer.ub = box.ub
    return box
