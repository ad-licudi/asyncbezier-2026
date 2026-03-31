from torch.utils.data import DataLoader
import numpy as np
from dataclasses import dataclass
from torch.optim import Optimizer
from typing import Dict, Optional
from sklearn.metrics import roc_curve, auc # type: ignore
from .training import train, test
from flwr.common import (
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    NDArray,
    NDArrays,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
    GetParametersIns,
    GetParametersRes,
    Number,
    Scalar,
    Status,
    Code
)
import torch
from collections import OrderedDict
from collections.abc import Callable
from typing import Union, TypeGuard, Type, Iterator
from flwr.client import Client

Criterion = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
Loader = DataLoader[dict[str, list[torch.Tensor]]]

def is_tensor_list(x: NDArrays | list[torch.Tensor]) -> TypeGuard[list[torch.Tensor]]:
    return len(x) > 0 and isinstance(x[0], torch.Tensor)

def get_parameters(net: torch.nn.Module) -> NDArrays:
    return [val.cpu().numpy() for _, val in net.state_dict().items()]

def set_parameters(net: torch.nn.Module, parameters: Union[NDArrays, list[torch.Tensor]], device: torch.device = torch.device("cpu")):
    if is_tensor_list(parameters):
        params_dict = zip(net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: v.clone() for k, v in params_dict})
    else:
        params_dict = zip(net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.from_numpy(np.copy(v)).to(device) for k, v in params_dict}) # type: ignore
    net.load_state_dict(state_dict, strict=True)

@dataclass
class HetConfig:
    sleep_prob: float       = 0.5
    sleep_proportion: float = 0.4
    min_sleep: int          = 40
    max_sleep: int          = 60


def extract_gradients(params: NDArrays, params_prime: NDArrays) -> NDArrays:
    return [p - p_ for p,p_ in zip(params, params_prime)]

def auc_metric(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    y_scores = outputs.data.cpu().numpy()[:, 1]
    fpr: NDArray
    tpr: NDArray
    fpr, tpr, _ = roc_curve(targets.cpu().numpy(), y_scores) # type: ignore
    auroc = float(auc(fpr,tpr))
    return auroc

from flwr_async.checkpointing import Checkpoint, CheckpointManager
from flwr.common.typing import Parameters
class AsyncClient(Client):
    def __init__(
        self,
        dataset: str,
        num_partitions: int,
        partition_id: int,
        net:          torch.nn.Module,
        trainloader:  "DataLoader[dict[str, list[torch.Tensor]]]",
        het_config:   HetConfig,
        optimizer:    Callable[[Iterator[torch.nn.Parameter]], Optimizer],
        device: torch.device,
        criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        run_id: str,
        valloader:    Optional["DataLoader[dict[str, list[torch.Tensor]]]"] = None,
        local_epochs: int = 1,
        return_gradients: bool = True,
        train_metrics: Dict[str, Callable[[torch.Tensor, torch.Tensor], Number]] = {},
        test_metrics: Dict[str, Callable[[torch.Tensor, torch.Tensor], Number]] = {},
        starting_point: Optional[str] = None,
        cp_mgr = None
    ) -> None:
        self.partition_id = partition_id
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        #epochs = random.random() * 1.5 + 0.5
        self.het_config = het_config
        epochs = local_epochs
        self.full_epochs = int(epochs)
        self.partial_epoch = epochs - self.full_epochs
        self.num_partitions = num_partitions
        #print (f"[CLIENT {partition_id}] TRAINING FOR E={epochs}")
        #self.min_sleep = self.max_sleep - 10
        self.is_sleeper = False
        self.dataset = dataset
        self.find_auc = (dataset in ["mimic", "eice"])
        self.local_batches = len(trainloader)
        self.device = device
        self.return_gradients = return_gradients
        self.optimizer = optimizer(net.parameters())
        self.criterion = criterion
        self.train_metrics = train_metrics
        self.test_metrics = test_metrics
        self.run_id = run_id
        self.starting_point = starting_point
        self.cp_mgr = cp_mgr

    # NOTE: _train fits self.net IN-PLACE
    def _train(self, parameters: NDArrays, local_epochs: int, proximal_mu: float, device: torch.device, local_batches: Optional[int] = None) -> tuple[float, dict[str, Scalar], Optional[NDArrays]]:
        self.net = self.net.to(device)
        set_parameters(self.net, parameters, device)
        train_loss, train_metrics = train(
            self.net,
            self.trainloader,
            self.optimizer,
            self.criterion,
            device,
            epochs=local_epochs, 
            proximal_mu=proximal_mu,
            metrics = self.train_metrics,
            total_batches=local_batches
        )
        return train_loss, train_metrics, None


    def get_parameters(self, ins: GetParametersIns) -> GetParametersRes:
        print(f"[Client {self.partition_id}] get_parameters")

        ndarrays: NDArrays
        if self.starting_point is not None:
            ndarrays = self.cp_mgr.load_starting_point(self.starting_point[0], self.starting_point[1])
        else:
            ndarrays = get_parameters(self.net)
        parameters = ndarrays_to_parameters(ndarrays)

        status = Status(code=Code.OK, message="Success")
        return GetParametersRes(
            status=status,
            parameters=parameters,
        )

    def fit(self, ins: FitIns) -> FitRes:
        config, parameters = ins.config, parameters_to_ndarrays(ins.parameters)
        
        old_ps = parameters.copy()

        print(f"[Client {self.partition_id}] fit, config: {config}, {len(self.trainloader)}")
        proximal_mu = 0.0 if ("proximal_mu" not in config) else float(config["proximal_mu"])

        if "lr" in config:
            for group in self.optimizer.param_groups:
                group['lr'] = float(config["lr"])
        if "weight_decay" in config:
            for group in self.optimizer.param_groups:
                group['weight_decay'] = float(config["weight_decay"])

        local_epochs = int(config["local_epochs"]) if "local_epochs" in config else self.full_epochs
        local_batches = int(config["local_batches"]) if "local_batches" in config else None

        print ("DEV NAME", config["dev_name"])
        device = torch.device(config["dev_name"])
        train_loss, train_metrics, params_to_send = self._train(parameters, local_epochs, proximal_mu, device, local_batches)

        #if self.is_sleeper and random.random() < self.het_config.sleep_prob:
        #    sleep(random.randint(self.het_config.min_sleep,self.het_config.max_sleep))
        
        # TODO: IPC HACK
        return_metrics = {
            "received_at": config["server_round"],
            "local_batches": self.local_batches,
            "local_epochs": local_epochs,
            "partition_id": self.partition_id,
            "num_partitions": self.num_partitions,
            "loss": train_loss,
            "dataset_name": self.dataset,
            "run_id": self.run_id
        }
        if local_batches is not None:
            return_metrics["executed_batches"] = local_batches

        for k in train_metrics:
            return_metrics[k] = train_metrics[k]

        if params_to_send is not None:
            parameters_updated = ndarrays_to_parameters(params_to_send)
        elif self.return_gradients:
            u_g = extract_gradients(old_ps, get_parameters(self.net))
            parameters_updated = ndarrays_to_parameters(u_g)
        else:
            parameters_updated = ndarrays_to_parameters(get_parameters(self.net))
        
        status = Status(code=Code.OK, message="Success")
        return FitRes(
            status=status,
            parameters=parameters_updated,
            num_examples=len(self.trainloader),
            metrics=return_metrics,
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        config, parameters = ins.config, parameters_to_ndarrays(ins.parameters)

        print(f"[Client {self.partition_id}] evaluate, config: {config}")
        set_parameters(self.net, parameters)
        testloader = self.valloader if self.valloader is not None else self.trainloader
        loss, test_metrics = test(
            self.net,
            testloader,
            self.criterion,
            self.device,
            metrics = self.test_metrics
        ) 

        status = Status(code=Code.OK, message="Success")
        return EvaluateRes(
            status=status,
            loss=float(loss),
            num_examples=len(testloader),
            metrics=test_metrics
        )
    
    def to_client(self):
        return self


