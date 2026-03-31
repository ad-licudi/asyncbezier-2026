import torch
import numpy as np
import time
from .training import test
from .async_client import Criterion, Loader, set_parameters, get_parameters
from torch import nn
from torch.optim import Optimizer
from flwr.common import NDArray
from typing import Tuple, Iterator, Optional
from collections.abc import Callable
from torch.nn import Parameter
import random
from leaf_models import FEMNIST_CNN, FEMNISTBezier
from nanogpt import GPT
from nanogpt_bezier import GPT as BezierGPT
from bezier_shufflenet import BezierXray
from shufflenet import ShuffleNetV2

def de_casteljau(points: list[torch.Tensor], t: float) -> torch.Tensor:
    while len(points) > 1:
        new_points: list[torch.Tensor] = [(1 - t) * points[i] + t * points[i + 1] for i in range(len(points) - 1)]
        points = new_points
    return points[0]

def learn_low_loss_bezier_curve(
    global_model: nn.Module,
    client_model: nn.Module,
    criterion: Criterion,
    trainloader: "Loader",
    optimizer_: Callable[[Iterator[Parameter]], Optimizer],
    device: torch.device,
    classifier_params: list[str],
    maxpool: bool = False,
    valloader: Optional["Loader"] = None,
    num_samples: int = 10, 
    epochs: int = 5,
    bezier_agg: bool = False,
    linear: bool = False,
    aggregation: bool = True,
    vertex_weighting: float = 1.0,
    weight_decay: float = 0.0,
    total_batches: Optional[int] = None,
    control_points: Optional[list[torch.Tensor]] = None,
    evaluate_losses: bool = False
) -> Tuple[list[torch.Tensor], list[float], list[list[torch.Tensor]], float, NDArray]:
    total_batches = None
    testloader = valloader if valloader is not None else trainloader
    print (classifier_params)
    global_params: list[torch.Tensor] = [global_model.state_dict()[k].clone().to(device) for k in global_model.state_dict().keys() if k in classifier_params]
    local_params: list[torch.Tensor] = [client_model.state_dict()[k].clone().to(device) for k in client_model.state_dict().keys() if k in classifier_params]
    
    best_loss: float = float('inf')
    best_params: list[torch.Tensor] = []
    t_values: NDArray = np.linspace(0, 1, num_samples)
    sampled_paths: list[list[torch.Tensor]] = []

    start_time: int = int(time.time() * 1000)

    # Initialize control points
    control_points_given = control_points is not None
    if control_points is None:
        control_points = [ (gp + lp) / 2 for gp,lp in zip(global_params, local_params)]
    
    if (not linear) and (not control_points_given):

        if isinstance(global_model, FEMNIST_CNN) and isinstance(client_model, FEMNIST_CNN):
            bezier_model = FEMNISTBezier(global_model.num_classes, global_model.in_channels, dropout = global_model.dp)
        elif isinstance(global_model, GPT) and isinstance(client_model, GPT):
            bezier_model = BezierGPT(global_model.config)
        elif isinstance(global_model, ShuffleNetV2) and isinstance(client_model, ShuffleNetV2):
            bezier_model = BezierXray(global_model.num_classes)
        else:
            raise NotImplementedError("Bezier interpolation learning only implemented for CNN, GPT, ShuffleNnet")
        bezier_model.set_endpoints(client_model, global_model)
        
        optimizer = optimizer_(bezier_model.parameters(), lr=0.001) # type:ignore
        if total_batches is not None: epochs = (total_batches // len(trainloader))+1
        executed_batches = 0
        bezier_model.train()

        init_cp = [ (gp + lp) / 2 for gp,lp in zip(global_params, local_params)]
        rng = np.random.default_rng()
        for _ in range(epochs):
            total_loss = 0.0
            
            
            for batch in trainloader:
                t = random.random()
                data, targets = batch["x"], batch["y"]
                optimizer.zero_grad() 
                
                data, target = data.to(device).to(torch.float32), targets.to(device)  
                rho = 0.2
                output = bezier_model(data, [(1-t)**2, 2*(1-t)*t, t**2])#[:,0]
                if isinstance(criterion, torch.nn.BCEWithLogitsLoss):
                    target = target.float()
                else: target = target.long()
                loss = criterion(output.float(), target)


                proximal_mu = 0.001
                proximal_term = torch.Tensor([0.0]).to(device)
                for local_weights, global_weights in zip(bezier_model.control_point_params(), init_cp):
                    dist = local_weights - global_weights
                    proximal_term += torch.sum(dist.flatten() * dist.flatten())
                proximal_term = (proximal_mu / 2) * proximal_term
                loss = loss + proximal_term

                loss.backward() # type: ignore
                optimizer.step()
                total_loss = total_loss + loss.item() 
                executed_batches += 1
                if executed_batches % 1000 == 0:
                    print (f"BEZ BATCH {executed_batches}/{len(trainloader) * epochs} ({epochs} EP)")
                global_params = bezier_model.get_control_points(idx = 0)
                control_points = bezier_model.get_control_points(idx = 1)
                local_params = bezier_model.get_control_points(idx = 2)      
                if total_batches is not None and executed_batches >= total_batches:
                    break

                rrr = []
                for c,g,l in zip(control_points, global_params, local_params):
                    mp_disp = c - (g + l) / 2
                    learned_movement =  l - g
                    corr = torch.dot(mp_disp.flatten(), learned_movement.flatten())
                    rrr.append([corr, torch.linalg.norm(mp_disp.flatten())])


    val_losses: list[float] = []
    losses: list[float] = []
    
    round_seed = 1337
    print ("Starting eval...")
    for t in tqdm(t_values):
        if linear:
            sampled_params: list[torch.Tensor] = [p + t * (p_ - p) for p,p_ in zip(global_params, local_params)]
        else:
            sampled_params: list[torch.Tensor] = [np.power(1-t, 2) * gp + (2*t*(1-t) * cp) + np.power(t,2) * lp for gp, cp, lp in zip(global_params, control_points, local_params)]

        
        if evaluate_losses:
            global_model_params: list[torch.Tensor] = []
            sampled_choices = 0
            for k in global_model.state_dict().keys():
                if k in classifier_params:
                    global_model_params.append(sampled_params[sampled_choices])
                    sampled_choices += 1
                else:
                    global_model_params.append(global_model.state_dict()[k])
            set_parameters(global_model, global_model_params)

            torch.manual_seed(round_seed) #type:ignore
            val_loss, _ = test(
                global_model,
                testloader, #type:ignore
                criterion,
                device
            ) 
            random.seed(round_seed)
            torch.manual_seed(round_seed)#type:ignore
            loss, _ = test(
                global_model,
                trainloader, #type:ignore
                criterion,
                device
            )
        else: loss,val_loss = 0.0,0.0

        sampled_paths.append(sampled_params)
        losses.append(loss)
        val_losses.append(val_loss)
        if loss < best_loss:
            best_loss = loss
            best_params = sampled_params
    print (f"{'Linear' if linear else 'Bezier'} sampling done in {int(time.time() * 1000) - start_time}ms. Best loss = {best_loss}, sum loss = {sum(losses)}")


    hd_points = np.array([
        np.concatenate([ p.flatten().detach().cpu().numpy() for p in sampled_point ])
        for sampled_point in sampled_paths
    ])


    total_loss: float = sum(losses)
    avg_t = 0.0

    if not bezier_agg:
        weighted_models = [np.zeros(p.shape) for p in best_params]
        for params,loss in zip(sampled_paths[1:], losses[1:]):
            #print (params, weighted_models)
            weighted_models = [p + loss * p_.cpu().detach().numpy() for p, p_ in zip(weighted_models, params)]
        sampled_params = [torch.Tensor(p / total_loss) for p in weighted_models]
    else:
        weighted_ts = 0
        for t,loss in zip(t_values[1:], losses[1:]):
            weighted_ts += t * loss
        avg_t = weighted_ts / total_loss
        sampled_params = [de_casteljau([gp, cp, lp], avg_t) for gp, cp, lp in zip(global_params, control_points, local_params)]
    

    if maxpool:
        global_model_params: list[torch.Tensor] = []
        sampled_choices = 0
        for k in global_model.state_dict().keys():
            if k in classifier_params:
                global_model_params.append(sampled_params[sampled_choices])
                sampled_choices += 1
            else:
                global_model_params.append(global_model.state_dict()[k])
        set_parameters(global_model, global_model_params)
        loss, _ = test(
            global_model,
            testloader,
            criterion,
            device
        ) 
        
        if loss < best_loss:
            best_loss = loss / best_loss
            print (f"AVERAGING FOUND BETTER RESULT {best_loss},{avg_t}")
            best_params = sampled_params
            total_loss += best_loss
        
        sampled_params = best_params
    
    best_t = 1
    return control_points, [total_loss], [sampled_params], best_t, hd_points
    