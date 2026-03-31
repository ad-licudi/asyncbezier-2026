from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import curve_models

from bezier_networks import BezierModule

FIXED_LAYER = [True, False, True]
FIX_POINTS = [True, False, True]

class FEMNIST_CNN(nn.Module):

    def __init__(self, num_classes: int, in_channels: int, device: Optional[torch.device] = None, dropout: float = 0.5):
        super(FEMNIST_CNN, self).__init__() # type: ignore

        self.dp = dropout
        self.in_channels = in_channels
        self.conv1 = nn.Conv2d(in_channels, 32, 5, padding='same')
        self.pool1 = nn.MaxPool2d(2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, 5, padding='same')
        self.pool2 = nn.MaxPool2d(2, stride=2)

        self.do     = nn.Dropout(p = dropout)

        self.fc1 = nn.Linear(3136, 2048)
        self.fc2 = nn.Linear(2048, num_classes)
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor):
        
        x = self.conv1(x)
        #print(x.shape)
        x = F.relu(self.pool1(x))
        #print(x.shape)
        x = self.conv2(x)
        #print(x.shape)
        x = F.relu(self.pool2(x))
        #print(x.shape)
        
        #print ("SHAPE", x.shape)
        x = self.do(x)
        x = x.view(-1, int(np.prod(x.shape[1:])))
        x = F.relu(self.fc1(x))
        logits = self.fc2(x)
        
        return F.log_softmax(logits, dim = -1)
    
class FEMNISTBezier(BezierModule[FEMNIST_CNN]):
    def __init__(self, num_classes: int, in_channels: int, device: Optional[torch.device] = None, dropout: float = 0.5, fix_points = FIX_POINTS):
        super(FEMNISTBezier, self).__init__(["conv1", "conv2", "fc1", "fc2"]) #type:ignore

        self.dp = dropout
        self.in_channels = in_channels
        self.conv1 = curve_models.Conv2d(in_channels, 32, 5, fix_points=FIX_POINTS, padding='same')
        self.pool1 = nn.MaxPool2d(2, stride=2)
        self.conv2 = curve_models.Conv2d(32, 64, 5, fix_points=FIX_POINTS, padding='same')
        self.pool2 = nn.MaxPool2d(2, stride=2)

        self.do     = nn.Dropout(p = dropout)

        self.fc1 = curve_models.Linear(3136, 2048, fix_points=FIXED_LAYER)
        self.fc2 = curve_models.Linear(2048, num_classes, fix_points=FIXED_LAYER)
        self.num_classes = num_classes
        self.ref_v:  dict[str, dict[str, torch.Tensor]] = {}

    def forward(self, x: torch.Tensor, coeffs_t: torch.Tensor):
        x = F.relu(self.pool1(self.conv1(x, coeffs_t)))
        x = F.relu(self.pool2(self.conv2(x, coeffs_t)))
        
        x = x.view(-1, int(np.prod(x.shape[1:])))
        x = F.relu(self.fc1(x, coeffs_t))
        logits = self.fc2(x, coeffs_t)
        
        return F.log_softmax(logits, dim = -1)
