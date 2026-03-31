from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import curve_models
from typing import TypeVar, Generic, Any

FIX_POINTS = [True, False, False]
FIXED_LAYER = [True, True, True]
NetT = TypeVar('NetT', bound=nn.Module)

def conv5x5curve(in_planes:int, out_planes:int, fix_points:list[bool], padding:int=0):
    return curve_models.Conv2d(in_planes, out_planes, kernel_size=5, fix_points=fix_points,
                         padding=padding)

def conv24curve(in_planes:int, out_planes:int, fix_points:list[bool], stride:int=1):
    print ("PASSED STRIDE", stride)
    return curve_models.Conv1d(in_planes, out_planes, kernel_size=24, fix_points=fix_points,
                         stride=stride)

class BezierModule(nn.Module, Generic[NetT]):
    def __init__(self, layer_names):
        super(BezierModule, self).__init__() #type:ignore
        self.layer_names = layer_names
    
    def set_params(self, net: NetT, idx: int = 0):
        for layer_name in self.layer_names:
            #print ("SETTING",layer_name)
            layer: curve_models.CurveModule[Any] = getattr(self, layer_name)
            layer.set_params(getattr(net, layer_name), idx)

    def set_local_params(self, local_net: NetT):
        self.set_params(local_net, 2)
    def set_global_params(self, global_net: NetT):
        self.set_params(global_net, 0)
    def set_endpoints(self, local_net: NetT, global_net: NetT):
        for layer_name in self.layer_names:
            #print ("SETTING LAYER", layer_name)
            layer: curve_models.CurveModule[Any] = getattr(self, layer_name)
            layer.set_endpoints(getattr(local_net, layer_name), getattr(global_net, layer_name))

    def get_control_points(self, orth: bool = True, idx: int = 1):
        points: list[torch.Tensor] = []
        for layer_name in self.layer_names:
            #print ("IN BEZIER MODULE, GETTING",idx,"FOR",layer_name)
            layer: curve_models.CurveModule[Any] = getattr(self, layer_name)
            points += layer.get_control_points(orth, idx)
        return points
    
    def control_point_params(self, idx: int = 1):
        points: list[torch.Tensor] = []
        for layer_name in self.layer_names:
            layer: curve_models.CurveModule[Any] = getattr(self, layer_name)
            points += layer.control_point_params(idx)
        return points