from .async_client import AsyncClient, HetConfig, set_parameters, get_parameters, Criterion
from torch.utils.data import DataLoader
from torch import nn
import numpy as np
from torch.optim import Optimizer
from typing import Dict, Optional
from sklearn.metrics import roc_curve, auc # type: ignore
from .training import train
from flwr.common import (
    NDArrays,
    Number,
    Scalar,
)
import torch
from collections.abc import Callable
from .fedmode_utils import learn_low_loss_bezier_curve
from .training import train
from pickle import dumps
from torch.nn import Parameter
from typing import Iterator
from copy import deepcopy
import os.path
import pickle
from flwr_async.checkpointing import CheckpointManager

def sigmoid(x : Number) -> Number:
    return 1 / (1 + np.exp(-x))

class FedModeClient(AsyncClient):
    def __init__(self,
        dataset: str,
        num_partitions: int,
        partition_id: int,
        net:          nn.Module,
        net_global:          nn.Module,
        trainloader:  "DataLoader[dict[str, list[torch.Tensor]]]",
        het_config:   HetConfig,
        optimizer:    Callable[[Iterator[Parameter]], Optimizer],
        device: torch.device,
        criterion: Criterion,
        run_id: str,
        valloader:    Optional["DataLoader[dict[str, list[torch.Tensor]]]"] = None,
        local_epochs: int = 1,
        return_gradients: bool = True,
        train_metrics: Dict[str, Callable[[torch.Tensor, torch.Tensor], Number]] = {},
        test_metrics: Dict[str, Callable[[torch.Tensor, torch.Tensor], Number]] = {},
        sampled_points: int = 10,
        freeform: bool = False,
        maxpool: bool = False,
        useval: bool = False,
        online: bool = False,
        vertex_weighting: float = 1.0,
        agg_points: bool = True,
        interleaving: bool = False,
        decouple: bool =False,
        bezier_agg: bool = False, 
        linear: bool = False,
        bezier_optimizer: Optional[Callable[[Iterator[Parameter]], Optimizer]] = None,
        bez_epochs: int = 3,
        starting_point: Optional[str] = None,
        decoupled_models: bool = False,
        cp_mgr: Optional[CheckpointManager] = None
    ):
        super(FedModeClient, self).__init__(dataset, num_partitions, partition_id, net, trainloader, het_config, optimizer, device, criterion, run_id, valloader, local_epochs, return_gradients, train_metrics, test_metrics, starting_point, cp_mgr)

        self.net_global = net_global
        self.decouple = decouple
        self.bezier_agg = bezier_agg
        self.sampled_points = sampled_points
        self.linear = linear
        self.interleaving = interleaving
        self.freeform = freeform
        self.agg_points = agg_points
        self.vertex_weighting = vertex_weighting
        self.online = online
        self.maxpool = maxpool
        self.useval = useval
        self.bezier_optimizer = bezier_optimizer if bezier_optimizer is not None else optimizer
        self.steps = 0
        self.bez_epochs = bez_epochs
        self.decoupled_models = decoupled_models
        self.model_inited = False

    def fedmode_client_update(self, global_model_params: NDArrays, mu: float, local_epochs: int, local_batches: Optional[int], device: torch.device):
        self.steps += 1
        self.net = self.net.to(device)
        self.net_global = self.net_global.to(device)
        global_model = self.net_global
        set_parameters(global_model, deepcopy(global_model_params), device)

        train_loss, train_metrics = train(
            self.net,
            self.trainloader,
            self.optimizer,
            self.criterion,
            device,
            epochs=local_epochs, 
            proximal_mu=mu,
            metrics = self.train_metrics,
            total_batches=local_batches
        )

        client_endpoint = [p.copy() for p in get_parameters(self.net)]

        classifier_params = list(global_model.state_dict().keys())

        if self.decouple:
            classifier_params = ['classifier.0.weight','classifier.0.bias']

        print ("MOVING TO CURVE LEARNING")
        control_point_tensors, losses, sampled_paths, best_t, _ = learn_low_loss_bezier_curve(
            self.net_global,
            self.net,
            self.criterion,
            self.trainloader,
            self.bezier_optimizer,
            device,
            classifier_params,
            num_samples = self.sampled_points,
            bezier_agg  = self.bezier_agg,
            linear      = self.linear,
            aggregation = self.agg_points,
            vertex_weighting = self.vertex_weighting,# if self.steps > 10 else 1.5,
            epochs = self.bez_epochs,
            valloader = self.valloader if self.useval else None,
            maxpool = self.maxpool,
            total_batches=local_batches
        )

        control_point: NDArrays = [ p.detach().cpu().clone().numpy() for p in control_point_tensors ]
        if self.decoupled_models:
            t = min(0.9, len(self.trainloader) / 25)
            new_client_params = [ (1 - t )**2 * g + 2 * t * (1-t) * c + t**2 * l for g,c,l in zip(global_model_params, control_point, client_endpoint) ]
            set_parameters(self.net, new_client_params, device)
        set_parameters(global_model, deepcopy(global_model_params), device)
        #with open(f"client_checkpoints/{self.run_id}_{self.partition_id}", "wb+") as f:
        #    pickle.dump(get_parameters(self.net), f)
        return sampled_paths, losses, best_t, train_loss, train_metrics, client_endpoint, control_point

   

    def _train(self, parameters: NDArrays, local_epochs: int, proximal_mu: float, device: torch.device, local_batches: Optional[int] = None) -> tuple[float, dict[str, Scalar], Optional[NDArrays]]:
        if not self.decoupled_models: set_parameters(self.net, parameters, device)
        else:
            fname = f"client_checkpoints/{self.run_id}_{self.partition_id}"
            if os.path.isfile(fname):
                print ("picking up!")
                with open(fname, "rb") as f:
                    set_parameters(self.net, pickle.load(f))
            else:
                set_parameters(self.net, parameters)
                self.model_inited = True
                print ("model inited!")

            
        sampled_paths, losses, best_t, train_loss, train_metrics, client_endpoint, control_point = self.fedmode_client_update(
            parameters,
            proximal_mu,
            local_epochs,
            local_batches,
            device
        )

        train_metrics["best_t"] = best_t
        if self.agg_points:
            train_metrics["fedmode_loss"] = losses[0]
        else:
            # TODO IPC HACK
            train_metrics["sampled_paths"] = dumps(sampled_paths)
            train_metrics["losses"]        = dumps(losses)

        return train_loss, train_metrics, client_endpoint + control_point

    def to_client(self):
        return self
