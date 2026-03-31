from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataclasses import dataclass
from client_util import compute_acc
from flwr_async.client.async_client import Criterion

from typing import Iterator
from collections.abc import Callable
from torch.optim import Optimizer
from torch.nn import Parameter
from flwr_datasets.partitioner import Partitioner
from flwr.common import Number

from shufflenet import XrayShuffleNet
from client_util import compute_multiauc, compute_multiauprc
from torch.utils.data import DataLoader
from nanogpt import GPT, GPTConfig

from leaf_models import FEMNIST_CNN


BatchType = dict[str, list[torch.Tensor]]
StandardDataLoader = DataLoader[BatchType]
OptimizerFactory = Callable[[Iterator[Parameter]], Optimizer]
CriterionFactory = Callable[[StandardDataLoader], Optimizer]
CriterionModifier = Callable[[Criterion, torch.Tensor, torch.Tensor], torch.Tensor]

@dataclass
class Scenario:
    name:           str
    dataset:        str
    criterion:      Criterion
    architecture:   Callable[[torch.device], nn.Module]
    num_partitions: int
    partitioner:    Partitioner
    train_metrics:  dict[str, Callable[[torch.Tensor, torch.Tensor], Number]]
    test_metrics:   dict[str, Callable[[torch.Tensor, torch.Tensor], Number]]
    leaf_loader:    Optional[Callable[[int], Tuple[StandardDataLoader, StandardDataLoader, StandardDataLoader]]] = None

class ScenarioFactory:
    def __init__(self, name, F, defaults):
        self.name = name
        self.F = F
        self.defaults = defaults
    
    def __call__(self, hypers = {}):
        for k in self.defaults:
            if k not in hypers: hypers[k] = self.defaults[k]
        
        return self.F(hypers, self.name), hypers
    

def xray_factory(device: torch.device):
    return XrayShuffleNet(8).to(device)

xray_pos_weights = np.array([ 8.69980102,39.38904899,7.41931366,4.63587011,18.39121411,16.70968251,77.35080363,20.14673708 ])
xray_pos_weights /= np.sum(xray_pos_weights)

XRayScenario = ScenarioFactory(
    "XRay", lambda hypers,name : Scenario(
        name = f"{hypers['num_clients']}Split{name}",
        dataset="cxr8",
        criterion=torch.nn.BCEWithLogitsLoss(pos_weight = torch.Tensor(xray_pos_weights)) if hypers["cws"] else torch.nn.BCEWithLogitsLoss(),
        architecture=xray_factory,
        num_partitions=hypers['num_clients'],
        partitioner=None,
        train_metrics={},#{"auc":(lambda a,b : compute_auc(a,b))},
        test_metrics={"auc": compute_multiauc, "auprc": compute_multiauprc},
        leaf_loader= lambda pd,idx : pd.get_non_iid_partition(idx,
                                                              hypers['num_clients'],
                                                              hypers['split_attr'],
                                                              test_split=hypers['test_split'],
                                                              dirichlet_alpha=hypers['dirichlet_alpha'],
                                                              val_split=hypers['val_split'])
    ), defaults = {
        "num_clients": 8,
        "test_split": 0.1,
        "dirichlet_alpha": 0,
        "val_split": 0.1,
        "split_attr": "identity",
        "cws": True,
        "bps": 5
    }
)
def shakespeare_factory(device: torch.device):
    shakespeare_conf = GPTConfig(
        block_size=80,
        vocab_size=128,
        n_layer=6,
        n_head=6,
        n_embd=126,
        dropout=0.1,
        bias=False
    )
    return GPT(shakespeare_conf).to(device)

ShakespeareScenario = ScenarioFactory(
    "Shakespeare", lambda hypers,name : Scenario(
        name = f"{hypers['num_clients']}Split{name}",
        dataset="shakespeare",
        criterion=torch.nn.NLLLoss(reduction="sum"),
        architecture=shakespeare_factory,
        num_partitions=hypers['num_clients'],
        partitioner=None,
        train_metrics={"acc":compute_acc},
        test_metrics={"acc":compute_acc},
        leaf_loader= lambda pd,idx : pd.get_non_iid_partition(idx,
                                                              hypers['num_clients'],
                                                              hypers['split_attr'],
                                                              test_split=hypers['test_split'],
                                                              dirichlet_alpha=hypers['dirichlet_alpha'],
                                                              val_split=hypers['val_split'])
    ), defaults = {
        "num_clients": 30,
        "test_split": 0.15,
        "dirichlet_alpha": 0,
        "val_split": 0.15,
        "split_attr": "play",
        "cws": True,
        "bps": 20
    }
)

def femnist_factory(device: torch.device):
    return FEMNIST_CNN(62, 1, device).to(device)
FEMNISTScenario = ScenarioFactory(
    "FEMNIST", lambda hypers,name : Scenario(
        name = f"{hypers['num_clients']}Split{name}",
        dataset="femnist",
        criterion=torch.nn.NLLLoss(reduction="sum"),
        architecture=femnist_factory,
        num_partitions=hypers['num_clients'],
        partitioner=None,
        train_metrics={"acc":compute_acc},
        test_metrics={"acc":compute_acc},
        leaf_loader= lambda pd,idx : pd.get_non_iid_partition(idx,
                                                              hypers['num_clients'],
                                                              hypers['split_attr'],
                                                              test_split=hypers['test_split'],
                                                              dirichlet_alpha=hypers['dirichlet_alpha'],
                                                              val_split=hypers['val_split'])
        ), defaults = {
        "num_clients": 30,
        "test_split": 0.15,
        "dirichlet_alpha": 0.5,
        "val_split": 0.15,
        "split_attr": "y",
        "cws": True,
        "bps": 15
    }
)
    
