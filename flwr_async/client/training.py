from torch.optim import Optimizer
from torch import nn
from torch.utils.data import DataLoader
import torch
from collections.abc import Callable
from typing import Dict, Optional
from copy import deepcopy
from flwr.common import Number, Scalar
import numpy as np

def train(
    net: nn.Module,
    trainloader: "DataLoader[dict[str, list[torch.Tensor]]]", 
    optimizer: Optimizer,
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: torch.device,
    epochs: int = 1,
    metrics: Dict[str, Callable[[torch.Tensor, torch.Tensor], Number]] = {},
    proximal_mu: float = 0.0,
    total_batches: Optional[int] = None
) -> tuple[float, dict[str, Scalar]]:
    """Train the network on the training set."""
    criterion = criterion.to(device)
    global_params = [p.clone().to(device) for p in net.parameters()]
    net.train()
    return_metrics_: dict[str, list[Number]] = {}
    epoch_loss = 0.0
    executed_batches = 0
    if total_batches is not None: epochs = (total_batches // len(trainloader))+1
    for epoch in range(epochs):
        epoch_loss = 0.0
        executed_examples = 0
        for batch in trainloader:
            #print ("moving tensor...")
            data, targets = batch["x"].to(device), batch["y"].to(device)
            #print ("doing training...")

            optimizer.zero_grad()

            outputs = net(data)
            if isinstance(criterion, torch.nn.BCEWithLogitsLoss):
                targets = targets.float()
            else: targets = targets.long()

            if proximal_mu > 0:
                proximal_term: torch.Tensor = torch.Tensor([0.0]).to(device)
                for local_weights, global_weights in zip(net.parameters(), global_params):
                    #print (local_weights.get_device(), global_weights.get_device())
                    dist = local_weights - global_weights
                    proximal_term += torch.sum(dist.flatten() * dist.flatten())
                loss = criterion(outputs.float(), targets) + (proximal_mu / 2) * proximal_term
            else:
                loss = criterion(outputs.float(), targets)

            loss.backward() # type: ignore
            optimizer.step()
            #print ("training step done! evaluating...")
            
            for k in metrics:
                if k not in return_metrics_:
                    return_metrics_[k] = []
                return_metrics_[k].append(metrics[k](outputs.cpu(), targets.cpu()))
            epoch_loss += loss.item()
            executed_batches += 1
            if executed_batches % 25 == 0:
                print (f"TRAIN BATCH {executed_batches}/{len(trainloader)} (DEVICE {device.type}:{device.index})")
            executed_examples += len(data)
            #print (len(data))
            if total_batches is not None and executed_batches >= total_batches:
                break
            #print ("next batch!")

        # average per-example loss
        epoch_loss /= executed_examples
        # average per-batch loss
        assert trainloader.batch_size is not None
        epoch_loss *= trainloader.batch_size
        #print (executed_examples, trainloader.batch_size)

        # TODO: other aggregators other than averaging
        print(f"Epoch {epoch+1}: train loss {epoch_loss}, metrics {[(k, np.mean(return_metrics_[k])) for k in return_metrics_]}")
    
    return_metrics: dict[str, Scalar] = {}
    for k in return_metrics_:
        this_metric = return_metrics_[k]
        
        if type(this_metric[0]) == bytes:
            return_metrics[k] = np.array([ np.frombuffer(m) for m in this_metric ])
            return_metrics[k] = np.mean(return_metrics[k], axis = 0)
            return_metrics[k] = np.ndarray.tobytes(return_metrics[k])
        else:
            return_metrics[k] = sum(this_metric) / len(this_metric)
    print (f"EXECUTED {executed_batches} BATCHES")
    return epoch_loss, return_metrics

def test(
    net: nn.Module,
    testloader: "DataLoader[dict[str, list[torch.Tensor]]]", 
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: torch.device,
    metrics: Dict[str, Callable[[torch.Tensor, torch.Tensor], Number]] = {},
    max_batches: Optional[int] = None,
    t_coeffs: Optional[list[float]] = None,
) -> tuple[float, dict[str, Scalar]]:
    """Evaluate the network on the entire test set."""
    criterion = criterion.to(device)
    loss = 0.0
    net.eval()
    return_metrics_: dict[str, list[Number]] = {}
    with torch.no_grad():
        executed_batches = 0
        executed_examples = 0
        #cum_outs, cum_targets = None, None
        cum_outs, cum_targets = [], []
        for i,batch in enumerate(testloader):
            if max_batches is not None and i >= max_batches: break
            #print ("moving tensor on...")
            data, targets = batch["x"].to(device), batch["y"].to(device)
            #print ("doing testing...")
            if t_coeffs is None:
                outputs = net(data)
            else:
                outputs = net(data, t_coeffs)
            
            if isinstance(criterion, torch.nn.BCEWithLogitsLoss):
                loss += criterion(outputs.float(), targets.float()).item()
            else:
                loss += criterion(outputs.float(), targets.long()).item()
            
            #print ("moving tensor off...")
            if cum_outs is None:
                cum_outs, cum_targets = outputs.cpu(), targets.cpu()
            else:
                cum_outs.append(outputs.cpu()); cum_targets.append(targets.cpu())
                #cum_outs = torch.cat((cum_outs, outputs.cpu()))
                #cum_targets = torch.cat((cum_targets, targets.cpu()))
            

            #print ("next batch!")
            executed_examples += len(data)
            executed_batches += 1
            #if executed_batches % 100 == 0:
            #    print (f"TEST BATCH {executed_batches}/{len(testloader)}")

        for k in metrics:
            if k not in return_metrics_:
                return_metrics_[k] = []
            return_metrics_[k].append(metrics[k](torch.cat(cum_outs), torch.cat(cum_targets)))
        loss /= executed_examples
        assert testloader.batch_size is not None
        loss *= testloader.batch_size

    return_metrics: dict[str, Scalar] = {}
    for k in return_metrics_:
        this_metric = return_metrics_[k]
        
        if type(this_metric[0]) == bytes:
            return_metrics[k] = np.array([ np.frombuffer(m) for m in this_metric ])
            return_metrics[k] = np.mean(return_metrics[k], axis = 0)
            return_metrics[k] = np.ndarray.tobytes(return_metrics[k])
        else:
            return_metrics[k] = sum(this_metric) / len(this_metric)
    return loss, return_metrics
