# THIS STRATEGY CARES ABOUT HANDLING PSEUDO-GRADIENT UPDATES ONLY

from typing import Optional, Union, Dict, Tuple

from flwr.common import (
    EvaluateIns,
    FitIns,
    FitRes,
    MetricsAggregationFn,
    NDArrays,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)

from time import time
from logging import INFO, WARN, DEBUG, WARNING # type: ignore
from flwr.server.strategy.fedavg import WARNING_MIN_AVAILABLE_CLIENTS_TOO_LOW
from flwr.common.logger import log
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from collections.abc import Callable

from ndarrays_util import ndarrays_mult,ndarrays_sub,ndarrays_add, ndarrays_gradientsurgery, ndarrays_hadamard
import flwr_async.server.strategy.util as rot_util

from .async_strategy import AsyncStrategy

from flwr.server.strategy import FedAvg

from threading import Lock

import numpy as np
from copy import deepcopy

from flwr_async.checkpointing import Checkpoint, CheckpointManager


AdjustmentFunction = Callable[
    ['ASGD', int, NDArrays, NDArrays, ClientProxy, FitRes],
    NDArrays
]
WeightingFunction = Callable[
    ['ASGD', int, NDArrays, NDArrays, ClientProxy, FitRes],
    Tuple[NDArrays, float]
]
StalenessFunction = Callable[
    ['ASGD', int, NDArrays, NDArrays, ClientProxy, FitRes],
    float
]
ConfigurationFunction = Callable[
    ['ASGD', int, Dict[str, Scalar], str],
    Dict[str, Scalar]
]
ConfigDict = Dict[str, Scalar]

def ndarrays_dist(A: NDArrays, B: NDArrays) -> float:
    return np.sqrt(np.sum(
        [np.power(a.flatten() - b.flatten(), 2).sum() for a,b in zip(A,B)]
    ))
def quadratic_bezier(t: float, A: NDArrays, C: NDArrays, B: NDArrays) -> NDArrays:
    return [
        (1 - t)**2 * a + 2 * t * (1-t) * c + t**2 * b
        for a,c,b in zip(A,C,B)
    ]

def orthodyn(old_global: NDArrays, old_local: NDArrays, new_global: NDArrays, is_grad: bool = False, ortho_correct: bool = False, threshold: float = 0):
    
    if is_grad:
        pos_pgrad = ndarrays_sub(old_global, old_local)
    else:
        pos_pgrad = ndarrays_sub(new_global, old_local)
    
    if ortho_correct:
        global_pgrad = ndarrays_sub(old_global, new_global)
        projected_pgrad = ndarrays_gradientsurgery(pos_pgrad, global_pgrad, threshold)
        return ndarrays_sub(new_global, projected_pgrad)
    else:
        return ndarrays_sub(new_global, pos_pgrad)


from dataclasses import dataclass,field
from pickle import dump, load
from typing import Any
def dict_factory():
    return {}

def update_old_checkpoint(filename: str, new_local: NDArrays, new_cp: Optional[NDArrays] = None):
    with open(f"model_checkpoints/{filename}", "rb") as f:
        cp: Checkpoint = load(f)
    cp.new_local = new_local
    if new_cp is not None: cp.new_cp = new_cp
    cp.save()

class ASGD(FedAvg, AsyncStrategy):
    """Federated Averaging strategy.

    Implementation based on https://arxiv.org/abs/1602.05629

    Parameters
    ----------
    fraction_fit : float, optional
        Fraction of clients used during training. In case `min_fit_clients`
        is larger than `fraction_fit * available_clients`, `min_fit_clients`

    """

    # pylint: disable=too-many-arguments,too-many-instance-attributes, line-too-long
    def __init__(
        self,
        *,
        # strategy customisation functions
        preprocessing_method: Optional[AdjustmentFunction] = None,
        adjustment_method:    Optional[AdjustmentFunction] = None,
        weighting_method:     Optional[WeightingFunction] = None,
        config_method:        Optional[ConfigurationFunction] = None,
        staleness_method:     Optional[StalenessFunction] = None,
        is_fedmode:           bool = False,
        # new optional parameter for specific use-case
        update_history_length: int = 0,
        # underlying FedAvg optional parameters
        fraction_fit:          float = 1.0,
        fraction_evaluate:     float = 1.0,
        min_fit_clients:       int = 2,
        min_evaluate_clients:  int = 2,
        min_available_clients: int = 2,
        initial_parameters:    Optional[Parameters] = None,
        partitioner_type:      str = "iid",
        cp_mgr: Optional[CheckpointManager] = None,
        # underlying callbacks from FedAvg
        evaluate_fn: Optional[
            Callable[
                [int, NDArrays, dict[str, Scalar]],
                Optional[tuple[float, dict[str, Scalar]]],
            ]
        ] = None,
        on_fit_config_fn:                Optional[Callable[[int], dict[str, Scalar]]] = None,
        on_evaluate_config_fn:           Optional[Callable[[int], dict[str, Scalar]]] = None,
        fit_metrics_aggregation_fn:      Optional[MetricsAggregationFn] = None,
        evaluate_metrics_aggregation_fn: Optional[MetricsAggregationFn] = None,
        pd = None,
        dc_trust_grad:       bool = False,
        dc_ortho_correct:    bool = False,
        dc_ortho_threshold:  float = 0,
        buffer_length = 1,
        beta_1 = 0.0,
        beta_2 = 0.0,
        delay_hinge = None,
        swa_threshold = None,
        swa_period = 30,
        rotate = True,
        bps = 2
    ) -> None:
        super(ASGD, self).__init__(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            initial_parameters=initial_parameters,
            evaluate_fn=evaluate_fn,
            on_fit_config_fn=on_fit_config_fn,
            on_evaluate_config_fn=on_evaluate_config_fn,
            fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
            evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn
        )

        if (
            min_fit_clients > min_available_clients
            or min_evaluate_clients > min_available_clients
        ):
            log(WARNING, WARNING_MIN_AVAILABLE_CLIENTS_TOO_LOW)
        
        self.preprocessing_method = preprocessing_method
        self.adjustment_method    = adjustment_method
        self.weighting_method     = weighting_method
        self.config_method        = config_method
        self.staleness_method     = staleness_method
        self.partitioner_type     = partitioner_type
        self.is_fedmode           = True

        self.pd = pd
        self.update_history_length = update_history_length

        # state variables
        self.old_models:          Dict[str, NDArrays] = {}
        self.client_models:       Dict[str, NDArrays] = {}
        self.new_models:          Dict[str, NDArrays] = {}
        self.skip_next:           Dict[str, bool] = {}
        self.old_filenames:       Dict[str, str] = {}
        self.momentum_ndarrays:   NDArrays = []
        self.recent_updates:      Dict[int, NDArrays] = {}
        self.client_losses:       Dict[str, float] = {}
        self.client_local_epochs: Dict[str, int] = {}
        self.client_staleness:    Dict[str, float] = {}
        self.local_batches:       Dict[str, int] = {}
        self.cum_local_batches:   Dict[str,int] = {}
        self.best_ts:             Dict[str, list[float]] = {}
        self.current_parameters:  Optional[Parameters] = None
        self.distributed_lock:    Lock = Lock()
        self.meansquare:          float = 1.0
        
        self.dc_trust_grad:       bool = dc_trust_grad
        self.dc_ortho_correct:    bool = dc_ortho_correct
        self.dc_ortho_threshold:  float = dc_ortho_threshold

        self.buffer_length = buffer_length

        self.cp_mgr = cp_mgr
        #self.cp_mgr.register_server("HERE")

        #TODO fix magic number
        self.num_clients = 25
        self.buffer = None
        self.n_buffer = 0

        self.mt, self.vt = None, None
        self.beta1, self.beta2 = beta_1, beta_2
        self.worst_delay = 0
        self.delay_hinge = delay_hinge
        self.swa_threshold = swa_threshold
        self.swa_samples = []
        self.swa_period = swa_period
        self.rotate = rotate
        self.bps = bps

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager: ClientManager
    ) -> list[tuple[ClientProxy, FitIns]]:
        """Configure the next round of training."""
        # Sample clients
        sample_size, min_num_clients = self.num_fit_clients(
            client_manager.num_available()
        )
        print ("SAMPLESIZE", sample_size)
        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=min_num_clients
        )

        # Return client/config pairs
        return [(client, self.configure_client_fit(server_round, parameters, client.cid, client_manager)) for client in clients]

    def configure_client_fit(
        self, server_round: int, parameters: Parameters, client_id: str, client_manager: ClientManager
    ) -> FitIns:
        """Configure the next round of training."""

        if (client_id in self.local_batches and self.local_batches[client_id] != 0):
            #max_local_batches = max([self.local_batches[k] for k in self.local_batches])
            #prio = max_local_batches / self.local_batches[client_id]
            ZERO_TIME = 1753778982
            ctime = int(time()) - ZERO_TIME
            prio = self.local_batches[client_id] + self.bps * ctime
        else: 
            #prio = 1.0
            prio = 0.0
        config: ConfigDict = { "server_round": server_round, "client_priority": prio }

        if self.config_method is not None:
            config = self.config_method(self, server_round, config, client_id)
        
        if self.on_fit_config_fn is not None:
            # Custom fit config function provided
            config = self.on_fit_config_fn(server_round)

        with self.distributed_lock:
            #if client_id in self.new_models:
            #    print (f"[{self.skip_next[client_id]}] sending old model to client {client_id}")
            #    #parameters = ndarrays_to_parameters(self.new_models[client_id])
            #    self.skip_next[client_id] = False
            #else:
            #    print (f"[{self.skip_next[client_id] if client_id in self.skip_next else '0'}] sending new model to client {client_id}")
            self.old_models[client_id] = parameters_to_ndarrays(parameters)
        return FitIns(parameters, config)

    def configure_client_evaluate(
        self, server_round: int, parameters: Parameters, client_id: str, client_manager: ClientManager
    ) -> EvaluateIns:
        """Configure the next round of evaluation."""
        config: ConfigDict = { "server_round": server_round }
        if self.on_evaluate_config_fn is not None:
            # Custom evaluation config function provided
            config = self.on_evaluate_config_fn(server_round)
        return EvaluateIns(parameters, config)

    def update_lambda(self, meansquare: float):
        with self.distributed_lock:
            if self.meansquare == 1.0:
                self.meansquare = meansquare
            else:
                self.meansquare = 0.95 * self.meansquare + 0.05 * meansquare
            print ("new msq", meansquare)
    
    def get_lambda(self) -> float:
        return 1.0 / np.sqrt(self.meansquare + 1e-7)

    def set_current_parameters(
        self, server_round: int, parameters: Parameters
    ) -> None:
        self.current_parameters = parameters
    
    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[Union[tuple[ClientProxy, FitRes], BaseException]],
    ) -> tuple[Optional[Parameters], dict[str, Scalar]]:
        """Aggregate fit results using weighted average."""
        if not results or self.current_parameters is None: 
            raise Exception("This should never happen!")
        
        
        params_prime = parameters_to_ndarrays(self.current_parameters)
        parameters_aggregated = []
        return_metrics = {}
        for client, res in results:
            recvd_params = parameters_to_ndarrays(res.parameters)
            update_gradients = [o - n for o,n in zip(self.old_models[client.cid],recvd_params)] 

            received_at = int(res.metrics["received_at"])
            if "local_batches" in res.metrics:
                self.local_batches[client.cid] = int(res.metrics["local_batches"])
                if "executed_batches" in res.metrics:
                    if client.cid not in self.cum_local_batches: self.cum_local_batches[client.cid] = 0
                    self.cum_local_batches[client.cid] += int(res.metrics["executed_batches"])
                elif "local_epochs" in res.metrics:
                    if client.cid not in self.cum_local_batches: self.cum_local_batches[client.cid] = 0
                    self.cum_local_batches[client.cid] += int(res.metrics["local_epochs"]) * int(res.metrics["local_batches"])
        

            if "best_t" in res.metrics:
                # Extract local endpoint and learned control point
                true_length = len(recvd_params) // 2
                local_endpoint, control_point = recvd_params[:true_length], recvd_params[true_length:]
                old_global, old_local, new_global = self.old_models[client.cid], local_endpoint, params_prime
                new_local = orthodyn(old_global, old_local, new_global, self.dc_trust_grad, self.dc_ortho_correct, self.dc_ortho_threshold)

                print ("MAYBE STALENESS ASGD....")
                if self.staleness_method is not None:
                    print ("COMPUTING CLIENT STALENESS...")
                    self.client_staleness[client.cid] = self.staleness_method(self, server_round, [
                        o - n for o,n in zip(params_prime,new_local)
                    ], params_prime, client, res)
            
                if self.weighting_method is not None:
                    _, step_proportion = self.weighting_method(self, server_round, [], [], client, res)
                else:
                    step_proportion = 0.25
                #step_proportion = 0.33
                print ("Step prop", step_proportion)

                old_midpoint = ndarrays_mult(1/2, ndarrays_add(old_global, old_local))
                new_midpoint = ndarrays_mult(1/2, ndarrays_add(new_global, new_local))
                old_disp = ndarrays_sub(control_point, old_midpoint)
                rot_disp = old_disp
                if self.rotate:
                    old_movement = ndarrays_sub(old_local, old_global)
                    new_movement = ndarrays_sub(new_local, new_global)
                    rot_disp = rot_util.ndarrays_rotate_displacement(old_movement, new_movement, old_disp)
                control_point = ndarrays_add(rot_disp, new_midpoint)
                local_endpoint = new_local

                #control_point = [ (a + b) / 2 for a,b in zip(local_endpoint, params_prime)]
                # Choose amount to step along curve
                endpoint_distance = ndarrays_dist(params_prime, local_endpoint)
                target_distance = endpoint_distance * step_proportion

                lo_t, hi_t = 0.0, 1.0
                lo_d, hi_d = 0.0, 1.0
                #print ("T",t)
                print ("PARAMS_PRIME", [p.shape for p in params_prime])
                print ("CONTROL_POINT", [p.shape for p in control_point])
                print ("LOCAL_ENDPOINT", [p.shape for p in local_endpoint])
                for t in np.linspace(0, 1.0, 500):
                    params_here = quadratic_bezier(t, params_prime, control_point, local_endpoint)
                    this_distance = ndarrays_dist(params_prime, params_here)
                    if this_distance < target_distance:
                        lo_t,lo_d = t,this_distance
                    else:
                        hi_t,hi_d = t,this_distance
                        break
                lerp_proportion = (target_distance - lo_d) / (hi_d - lo_d)
                chosen_t = lo_t + lerp_proportion * (hi_t - lo_t)
                chosen_t = step_proportion
                print (f"CHOOSING t {chosen_t} ({lo_d},{hi_d},{lo_t},{hi_t})/{endpoint_distance}/{step_proportion}")
                # Set new params to this chosen point on curve 
                new_global_params = quadratic_bezier(chosen_t, params_prime, control_point, local_endpoint)
                update_gradients = [ p - p_ for p,p_ in zip(params_prime, new_global_params)]
                #update_gradients = [ step_proportion * (p - p_) for p,p_ in zip(params_prime, local_endpoint)]
            else:
                local_endpoint = recvd_params
                #self.client_models[client.cid] = local_endpoint
                old_global, old_local, new_global = self.old_models[client.cid], local_endpoint, params_prime
                new_local = orthodyn(old_global, old_local, new_global, self.dc_trust_grad, self.dc_ortho_correct, self.dc_ortho_threshold)

                update_gradients = [ p - p_ for p,p_ in zip(params_prime, new_local)]
            
            

            print ("RECEIVED UPDATES:", [p.sum() for p in update_gradients])
            if self.staleness_method is not None and "best_t" not in res.metrics:
                self.client_staleness[client.cid] = self.staleness_method(self, server_round, update_gradients, params_prime, client, res)
            
            if self.preprocessing_method is not None:
                update_gradients = self.preprocessing_method(self, server_round, update_gradients, params_prime, client, res)
            
            #local_batches = [(self.local_batches[c], self.client_local_epochs[c], self.cum_local_batches[c]) for c in self.client_local_epochs]
            #up_mag = sum(np.linalg.norm(p.flatten()) for p in update_gradients)
            #print (f"[STRATEGY EVAL] Current local batch counts are {local_batches}.\n[STRATEGY EVAL {self.local_batches[client.cid]}] Gradient update magnitude before scaling {up_mag}")

            if self.update_history_length > 0:
                if len(self.recent_updates) < self.update_history_length:
                    self.recent_updates[received_at] = deepcopy(update_gradients)
                else:
                    min_ts = min(self.recent_updates.keys())
                    if received_at > min_ts:
                        self.recent_updates.pop(min_ts, None)
                        self.recent_updates[received_at] = deepcopy(update_gradients)

            if self.adjustment_method is not None:
                update_gradients = self.adjustment_method(self, server_round, update_gradients, params_prime, client, res)

            if self.beta1 > 0:
                if self.mt is None:
                    self.mt = update_gradients
                    self.vt = ndarrays_hadamard(update_gradients, update_gradients)
                    self.vhat = ndarrays_hadamard(update_gradients, update_gradients)
                else:
                    self.mt = ndarrays_add(ndarrays_mult(self.beta1, self.mt), ndarrays_mult(1 - self.beta1, update_gradients))
                    self.vt = ndarrays_add(ndarrays_mult(self.beta2, self.vt), ndarrays_mult(1 - self.beta2, ndarrays_hadamard(update_gradients, update_gradients)))
                    self.vhat = [ np.maximum(a,b) for a,b in zip(self.vhat,self.vt) ]
                update_gradients = [ m / (1e-6 + np.sqrt(v)) for m,v in zip(self.mt, self.vhat)]

            if self.weighting_method is not None and "best_t" not in res.metrics:
                update_gradients, weight_used = self.weighting_method(self, server_round, update_gradients, params_prime, client, res)
                res.metrics["weight_used"] = weight_used
            if self.delay_hinge is not None:
                c_delay = server_round - received_at
                self.worst_delay = max(self.worst_delay, c_delay)
                if self.worst_delay >= self.delay_hinge:
                    update_gradients = [ u / self.worst_delay for u in update_gradients ]

            #update_gradients = ndarrays_mult(0.33, update_gradients)

            parameters_aggregated = params_prime
            log(INFO, f"[Client {client.cid}] Received with delay {received_at - server_round}. Lambda given {self.get_lambda()}, trained on {res.num_examples} batches")
                
            if self.buffer_length > 1:
                if self.buffer is None: self.buffer = update_gradients
                else: self.buffer = ndarrays_add(self.buffer, update_gradients)
                self.n_buffer += 1

                if self.n_buffer >= self.buffer_length:
                    print (f"APPLYING BUFFERED UPDATE")
                    parameters_aggregated = [ p - p_ for p,p_ in zip(
                        params_prime, 
                        self.buffer
                    )]
                    self.n_buffer = 0
                    self.buffer = None
                else:
                    print (f"BUFFERING {self.n_buffer}/{self.buffer_length}")
            else:
                parameters_aggregated = [ p - p_ for p,p_ in zip(
                    params_prime, 
                    update_gradients
                )]

            if server_round % 10 == 0:
                checkpoint = Checkpoint(
                    str(res.metrics["run_id"]),
                    { "global": parameters_aggregated, "local": recvd_params }
                )
                self.cp_mgr.save_checkpoint(server_round, checkpoint)

        if (self.swa_threshold is not None 
            and server_round > self.swa_threshold
            and server_round % self.swa_period == 0):
                self.swa_samples.append(parameters_aggregated)
                parameters_aggregated = np.array(self.swa_samples).mean(axis = 0)
                
        # Aggregate custom metrics if aggregation fn was provided
        metrics_aggregated = {}
        if self.fit_metrics_aggregation_fn:
            fit_metrics = [(res.num_examples, res.metrics) for _, res in results]
            metrics_aggregated = self.fit_metrics_aggregation_fn(fit_metrics)
        elif server_round == 1:  # Only log this warning once
            log(WARNING, "No fit_metrics_aggregation_fn provided")

        return ndarrays_to_parameters(parameters_aggregated), metrics_aggregated