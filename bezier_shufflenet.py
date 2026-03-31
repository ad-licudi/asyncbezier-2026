from functools import partial
from typing import Any, Callable, Optional
import torch
import torch.nn as nn
from torch import Tensor
from torchvision.models import ShuffleNet_V2_X1_5_Weights
WEIGHTS = ShuffleNet_V2_X1_5_Weights.IMAGENET1K_V1.get_state_dict()
import shufflenet
from bezier_networks import BezierModule
import curve_models

FIX_POINTS = [True, False, True]
FIXED_LAYER = [True, True, True]
EMBEDDING_LAYER = FIX_POINTS
CLASSIFIER_LAYER = FIXED_LAYER


class BezierSequential(nn.Module):
    def __init__(self, modules):
        super(BezierSequential, self).__init__() #type:ignore
        self.modules = modules
    
    def forward(self, x, coeffs_t):
        for module in self.modules:
            if not hasattr(module, 'set_endpoints'): continue
            x = module(x, coeffs_t)
        return x

    def set_params(self, modules: nn.Sequential, idx: int = 0):
        for ours,theirs in zip(self.modules, modules):
            ours.set_params(theirs, idx)

    def set_local_params(self, local_net: nn.Sequential):
        self.set_params(local_net, 2)
    def set_global_params(self, global_net: nn.Sequential):
        self.set_params(global_net, 0)

    def set_endpoints(self, local_net: nn.Sequential, global_net: nn.Sequential):
        for ours,local_module,global_module in zip(self.modules, local_net, global_net):
            if not hasattr(ours, 'set_endpoints'): continue
            ours.set_endpoints(local_module, global_module)

    def get_control_points(self, orth: bool = True, idx: int = 1):
        points: list[torch.Tensor] = []
        for module in self.modules:
            if not hasattr(module, 'get_control_points'): continue
            #print ("GETTING ENDPOINT",idx,"FOR MODULE")
            points += module.get_control_points(orth, idx)
        return points
    
    def control_point_params(self, idx: int = 1):
        points: list[torch.Tensor] = []
        for module in self.modules:
            if not hasattr(module, 'control_point_params'): continue
            points += module.control_point_params(idx)
        return points


def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    batchsize, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups

    # reshape
    x = x.view(batchsize, groups, channels_per_group, height, width)

    x = torch.transpose(x, 1, 2).contiguous()

    # flatten
    x = x.view(batchsize, num_channels, height, width)

    return x


class InvertedResidual(BezierModule[shufflenet.InvertedResidual]):
    def __init__(self, inp: int, oup: int, stride: int, fix_points) -> None:
        super().__init__(['branch1', 'branch2'])

        self.fix_points = fix_points
        if not (1 <= stride <= 3):
            raise ValueError("illegal stride value")
        self.stride = stride

        branch_features = oup // 2
        if (self.stride == 1) and (inp != branch_features << 1):
            raise ValueError(
                f"Invalid combination of stride {stride}, inp {inp} and oup {oup} values. If stride == 1 then inp should be equal to oup // 2 << 1."
            )

        if self.stride > 1:
            self.branch1 = BezierSequential([
                self.depthwise_conv(inp, inp, kernel_size=3, fix_points=fix_points, stride=self.stride, padding=1),
                curve_models.BatchNorm2d(inp, fix_points, track_running_stats=False),
                curve_models.Conv2d(inp, branch_features, kernel_size=1, fix_points=fix_points, stride=1, padding=0, bias=False),
                curve_models.BatchNorm2d(branch_features, fix_points, track_running_stats=False),
                nn.ReLU(inplace=True),
            ])
        else:
            self.branch1 = BezierSequential([])

        self.branch2 = BezierSequential([
            curve_models.Conv2d(
                inp if (self.stride > 1) else branch_features,
                branch_features,
                kernel_size=1,
                fix_points=fix_points,
                stride=1,
                padding=0,
                bias=False,
            ),
            curve_models.BatchNorm2d(branch_features, fix_points, track_running_stats=False),
            nn.ReLU(inplace=True),
            self.depthwise_conv(branch_features, branch_features, kernel_size=3, fix_points=fix_points, stride=self.stride, padding=1),
            curve_models.BatchNorm2d(branch_features, fix_points=fix_points, track_running_stats=False),
            curve_models.Conv2d(branch_features, branch_features, kernel_size=1, fix_points=fix_points, stride=1, padding=0, bias=False),
            curve_models.BatchNorm2d(branch_features, fix_points=fix_points, track_running_stats=False),
            nn.ReLU(inplace=True),
        ])

    @staticmethod
    def depthwise_conv(
        i: int, o: int, kernel_size: int, fix_points, stride: int = 1, padding: int = 0, bias: bool = False,
    ) -> nn.Conv2d:
        return curve_models.Conv2d(i, o, kernel_size, fix_points, stride, padding, bias=bias, groups=i)

    def forward(self, x: Tensor, coeffs_t) -> Tensor:
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2, coeffs_t)), dim=1)
        else:
            out = torch.cat((self.branch1(x, coeffs_t), self.branch2(x, coeffs_t)), dim=1)

        out = channel_shuffle(out, 2)

        return out


class BezierShuffleNetV2(BezierModule[shufflenet.ShuffleNetV2]):
    def __init__(
        self,
        stages_repeats: list[int],
        stages_out_channels: list[int],
        num_classes: int = 1000,
        inverted_residual: Callable[..., nn.Module] = InvertedResidual,
    ) -> None:
        super().__init__(['conv1', 'stage2', 'stage3', 'stage4', 'conv5', 'grafted_classifier'])

        if len(stages_repeats) != 3:
            raise ValueError("expected stages_repeats as list of 3 positive ints")
        if len(stages_out_channels) != 5:
            raise ValueError("expected stages_out_channels as list of 5 positive ints")
        self._stage_out_channels = stages_out_channels

        input_channels = 3
        output_channels = self._stage_out_channels[0]
        self.conv1 = BezierSequential([
            curve_models.Conv2d(input_channels, output_channels, 3, EMBEDDING_LAYER, 2, 1, bias=False),
            curve_models.BatchNorm2d(output_channels, fix_points=EMBEDDING_LAYER, track_running_stats=False),
            nn.ReLU(inplace=True),
        ])
        input_channels = output_channels

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Static annotations for mypy
        self.stage2: BezierSequential
        self.stage3: BezierSequential
        self.stage4: BezierSequential
        stage_names = [f"stage{i}" for i in [2, 3, 4]]
        for name, repeats, output_channels in zip(stage_names, stages_repeats, self._stage_out_channels[1:]):
            fix_points = CLASSIFIER_LAYER if name in ("stage4",) else EMBEDDING_LAYER
            seq = [inverted_residual(input_channels, output_channels, 2, fix_points=fix_points)]
            for i in range(repeats - 1):
                seq.append(inverted_residual(output_channels, output_channels, 1, fix_points=fix_points))
            setattr(self, name, BezierSequential(seq))
            input_channels = output_channels

        output_channels = self._stage_out_channels[-1]
        self.conv5 = BezierSequential([
            curve_models.Conv2d(input_channels, output_channels, 1, CLASSIFIER_LAYER, 1, 0, bias=False),
            curve_models.BatchNorm2d(output_channels, fix_points=CLASSIFIER_LAYER, track_running_stats=False),
            nn.ReLU(inplace=True),
        ])

        self.grafted_classifier = curve_models.Linear(output_channels, num_classes, fix_points=CLASSIFIER_LAYER)

        sd = { k: WEIGHTS[k] if k in WEIGHTS else self.state_dict()[k] for k in self.state_dict() }
        #print (WEIGHTS.keys(), self.state_dict().keys())
        self.load_state_dict(sd, strict = False)
        self.do = nn.Dropout(p = 0.4)

    def _forward_impl(self, x: Tensor, coeffs_t) -> Tensor:
        # See note [TorchScript super()]
        x = self.conv1(x, coeffs_t)
        x = self.maxpool(x)
        x = self.stage2(x, coeffs_t)
        x = self.stage3(x, coeffs_t)
        x = self.stage4(x, coeffs_t)
        x = self.conv5(x, coeffs_t)
        x = x.mean([2, 3])  # globalpool
        x = self.do(x)
        x = self.grafted_classifier(x, coeffs_t)
        return x

    def forward(self, x: Tensor, coeffs_t) -> Tensor:
        return self._forward_impl(x, coeffs_t)


# [4, 8, 4], [24, 116, 232, 464, 1024]     x1.0
def BezierXray(
        num_classes: int = 1000
    ):
        return BezierShuffleNetV2([4, 8, 4], [24, 176, 352, 704, 1024], num_classes=num_classes)
