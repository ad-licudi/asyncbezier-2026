"""
This file taken from https://github.com/timgaripov/dnn-mode-connectivity
"""

import numpy as np
import math
import torch
import torch.nn.functional as F
from torch.nn import Module, Parameter
from torch.nn.modules.utils import _pair
from scipy.special import binom
from typing import TypeVar, Generic
import torch

LayerT = TypeVar('LayerT', bound=Module)

class CurveModule(Module, Generic[LayerT]):

    def __init__(self, fix_points, parameter_names=()):
        super(CurveModule, self).__init__()
        self.fix_points = fix_points
        self.num_bends = len(self.fix_points)
        self.parameter_names = parameter_names
        self.l2 = 0.0

    def compute_weights_t(self, coeffs_t):
        t = coeffs_t[1] / 2 + coeffs_t[2]
        w_t = [None] * len(self.parameter_names)
        self.l2 = 0.0
        for i, parameter_name in enumerate(self.parameter_names):
            for j, coeff in enumerate(coeffs_t):
                parameter = getattr(self, '%s_%d' % (parameter_name, j))
                if parameter is not None:
                    if w_t[i] is None:
                        w_t[i] = parameter * coeff
                    else:
                        w_t[i] += parameter * coeff
            if w_t[i] is not None:
                self.l2 += torch.sum(w_t[i] ** 2)
        return w_t
    
    def set_params(self, layer: LayerT, idx: int = 0):
        for parameter_name in self.parameter_names:
            param = getattr(self, f"{parameter_name}_{idx}")
            param.data = getattr(layer, parameter_name).data

    def set_endpoints(self, local_layer: LayerT, global_layer: LayerT):
        self.set_params(global_layer, 0)
        self.set_params(local_layer, 2)

        for parameter_name in self.parameter_names:
            param = getattr(self, f"{parameter_name}_1")
            param.data = (getattr(local_layer, parameter_name).data + getattr(local_layer, parameter_name).data) / 2

    def get_control_points(self, orth: bool = True, idx: int = 1):
        points: list[torch.Tensor] = []
        for parameter_name in self.parameter_names:
            param = getattr(self, f"{parameter_name}_{idx}")
            points.append(param.data)
        return points
    
    def control_point_params(self, idx: int = 1):
        points: list[Parameter] = []
        for parameter_name in self.parameter_names:
            param = getattr(self, f"{parameter_name}_{idx}")
            points.append(param)
        return points


class Linear(CurveModule):

    def __init__(self, in_features, out_features, fix_points, bias=True):
        super(Linear, self).__init__(fix_points, ('weight', 'bias') if bias else ('weight',))
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.l2 = 0.0
        for i, fixed in enumerate(self.fix_points):
            self.register_parameter(
                'weight_%d' % i,
                Parameter(torch.Tensor(out_features, in_features), requires_grad=not fixed)
            )
        for i, fixed in enumerate(self.fix_points):
            if bias:
                self.register_parameter(
                    'bias_%d' % i,
                    Parameter(torch.Tensor(out_features), requires_grad=not fixed)
                )
            else:
                self.register_parameter('bias_%d' % i, None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.in_features)
        for i in range(self.num_bends):
            getattr(self, 'weight_%d' % i).data.uniform_(-stdv, stdv)
            bias = getattr(self, 'bias_%d' % i)
            if bias is not None:
                bias.data.uniform_(-stdv, stdv)

    def forward(self, input, coeffs_t):
        weights = self.compute_weights_t(coeffs_t)
        weight_t = weights[0]
        bias_t = weights[1] if self.bias else None
        return F.linear(input, weight_t, bias_t)
    


class Conv2d(CurveModule):

    def __init__(self, in_channels, out_channels, kernel_size, fix_points, stride=1,
                 padding=0, dilation=1, groups=1, bias=True):
        lns = ['weight']
        if bias: lns.append('bias')
        super(Conv2d, self).__init__(fix_points, lns)
        if in_channels % groups != 0:
            raise ValueError('in_channels must be divisible by groups')
        if out_channels % groups != 0:
            raise ValueError('out_channels must be divisible by groups')
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        if type(padding) != str: padding = _pair(padding)
        dilation = _pair(dilation)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        for i, fixed in enumerate(self.fix_points):
            self.register_parameter(
                'weight_%d' % i,
                Parameter(
                    torch.Tensor(out_channels, in_channels // groups, *kernel_size),
                    requires_grad=not fixed
                )
            )
        for i, fixed in enumerate(self.fix_points):
            if bias:
                self.register_parameter(
                    'bias_%d' % i,
                    Parameter(torch.Tensor(out_channels), requires_grad=not fixed)
                )
            else:
                self.register_parameter('bias_%d' % i, None)
        self.reset_parameters()

    def reset_parameters(self):
        n = self.in_channels
        for k in self.kernel_size:
            n *= k
        stdv = 1. / math.sqrt(n)
        for i in range(self.num_bends):
            getattr(self, 'weight_%d' % i).data.uniform_(-stdv, stdv)
            bias = getattr(self, 'bias_%d' % i)
            if bias is not None:
                bias.data.uniform_(-stdv, stdv)

    def forward(self, input, coeffs_t):
        res =  self.compute_weights_t(coeffs_t)
        weight_t = res[0]
        bias_t = res[1] if len(res) > 1 else None

        return F.conv2d(input, weight_t, bias_t, self.stride,
                        self.padding, self.dilation, self.groups)
