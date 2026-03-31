from flwr.common import (
    FitRes,
    NDArrays,
    NDArray
)

from .asgd import ASGD, AdjustmentFunction, WeightingFunction

from logging import INFO, WARN, DEBUG #type: ignore
from flwr.common.logger import log    #type: ignore
from flwr.server.client_proxy import ClientProxy

import numpy as np
from typing import Tuple, Optional

class SequentialAdjustment:
    def __init__(self, adjustments: list[AdjustmentFunction]):
        self.adjustments = adjustments
    
    def __call__(self, strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes) -> NDArrays:
        for f in self.adjustments:
            update_gradients = f(strategy, server_round, update_gradients, params, client, res)
        return update_gradients

class SequentialWeighting:
    def __init__(self, weightings: list[WeightingFunction]):
        self.weightings = weightings
    
    def __call__(self, strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes) -> Tuple[NDArrays, float]:
        w = 1.0
        for f in self.weightings:
            update_gradients, w_ = f(strategy, server_round, update_gradients, params, client, res)
            w *= w_
        return update_gradients, w



def fedmode_reweight(strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes) -> Tuple[NDArrays, float]:
    w = 1.0
    if "fedmode_loss" in res.metrics.keys():
        strategy.client_losses[client.cid] = float(res.metrics.pop("fedmode_loss", 0.0))
        print (f"[{client.cid}] RECEIVED with LOSS {strategy.client_losses[client.cid]}")
        weight_sum = sum([strategy.client_losses[c] for c in strategy.client_losses])
        w = strategy.client_losses[client.cid] / weight_sum
        update_gradients = [p * w  for p in update_gradients]

    return update_gradients, w


class staleness_decay:
    def __init__(self, base: Optional[float] = None):
        self.base = base

    def __call__(self, strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes) -> Tuple[NDArrays, float]:
        w = 1.0
        if client.cid in strategy.client_staleness:
            if self.base is not None:
                w = np.power(self.base, strategy.client_staleness[client.cid])
            else:
                w = strategy.client_staleness[client.cid]
            print ("[+] USED GRADIENT REWEIGHTING", w)
            res.metrics["grad_rw"] = w
            update_gradients = [p * w  for p in update_gradients]

        return update_gradients, w

class proportion_weighting:
    def __init__(self, total_batches: float = 200, mult: float = 1.0, balance: bool = True):
        self.total_batches, self.mult, self.balance = total_batches, mult, balance

    def __call__(self, strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes) -> Tuple[NDArrays, float]:
        w = self.mult
        if self.balance: w *= (res.num_examples / self.total_batches)
        update_gradients = [p * w  for p in update_gradients]
        return update_gradients, w

def dominance_penalty(strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes) -> Tuple[NDArrays, float]:
    w = np.mean([strategy.cum_local_batches[c] for c in strategy.cum_local_batches]) / strategy.cum_local_batches[client.cid]
    update_gradients = [p * w  for p in update_gradients]
    return update_gradients, float(w)

def hessian_delay_correct(strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes) -> NDArrays:
    received_at = int(res.metrics["received_at"])
    c_delay = max(-len(strategy.old_models), received_at - server_round)
    diff_term: NDArrays = []
    with strategy.distributed_lock:
        if c_delay != 0:
            old_model = strategy.old_models[client.cid]
            diff_term = [p_p - o_m for p_p,o_m in zip(params,old_model)]

    squares: NDArrays = [np.power(p, 2) for p in update_gradients]
    c_mean_square: float = sum([np.sum(p, dtype=np.float32) for p in squares])

    strategy.update_lambda(c_mean_square)
    if c_delay != 0:
        update_gradients = [p + (strategy.get_lambda() * dt) * pp for p,dt,pp in zip(update_gradients, diff_term, squares)]
    return update_gradients



def hessian_delay_correct(strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes, lambda_0 = 1.0) -> NDArrays:
    received_at = int(res.metrics["received_at"])
    c_delay = max(-len(strategy.old_models), received_at - server_round)
    diff_term: NDArrays = []
    with strategy.distributed_lock:
        if c_delay != 0:
            old_model = strategy.old_models[client.cid]
            diff_term = [p_p - o_m for p_p,o_m in zip(params,old_model)]

    squares: NDArrays = [np.power(p, 2) for p in update_gradients]
    c_mean_square: float = sum([np.sum(p, dtype=np.float32) for p in squares])

    strategy.update_lambda(c_mean_square)
    #print ("sqs", squares)
    if c_delay != 0:
        update_gradients = [p + (lambda_0 * strategy.get_lambda()) * dt * pp for p,dt,pp in zip(update_gradients, diff_term, squares)]
    return update_gradients

def proj(p: NDArray, q: NDArray, deg: float = 1.0):
    s = p.shape
    p_f, q_f = p.flatten(), q.flatten()
    return (p_f - deg * (np.sum(p_f @ q_f) / np.sum(p_f @ p_f)) * q_f).reshape(s)

def gradient_surgery(strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes) -> NDArrays:
    received_at = int(res.metrics["received_at"])

    # TODO: implement decay as we go along the recent updates
    for ts in list(sorted(strategy.recent_updates.keys()))[::-1]:
        if ts > received_at:
            update_gradients = [
                proj(p, q) if np.sum(p.flatten() @ q.flatten()) < 0 else p
                for p,q in zip(update_gradients, strategy.recent_updates[ts])
            ]
    return update_gradients

class ordered_momentum:
    def __init__(self, momentum: float):
        self.momentum = momentum

    def __call__(self, strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes) -> NDArrays:
        if self.momentum <= 0: return update_gradients
        received_at = int(res.metrics["received_at"])
        c_delay = server_round - received_at

        if len(strategy.momentum_ndarrays) == 0:
            strategy.momentum_ndarrays = [ np.zeros(p.shape) for p in update_gradients]

        update_gradients = [
            g * (1 - np.power(self.momentum, 1 + c_delay)) / (1 - self.momentum) + self.momentum * u
            for g,u in zip(
                update_gradients,
                strategy.momentum_ndarrays
        )]

        strategy.momentum_ndarrays = [ 
            self.momentum * u - np.power(self.momentum, c_delay) * p
            for u,p in zip(strategy.momentum_ndarrays, update_gradients) ]

        return update_gradients

    









    #update_gradients = [p * clr for p in update_gradients]
    #if "old_params" in res.metrics:
    #    res.metrics.pop("old_params", None)454


        #global_model = aggregate_models(global_model, intersection_point)
        #global_model_params = [param.data.clone() for param in global_model.parameters()]


        #for k in range(0, num_clients):
        #    local_model =client_models[k]
        #    DF[k], Val_AUC[k],cur,cur_apr = evaluate_models(k, Loaders, local_model, criterion, device, DF[k], Val_AUC, LOSS[k],'prop')
        #    print(f'Node : {k:.1f} || Train Loss {LOSS[k]:.3f} || Best Val AUC {Val_AUC[k]:.3f} || Current AUC {cur:.3f}|| Curr APR {cur_apr:.3f}')
        #print('=======================================')#

        #AUC=0
        #for k in range(0, num_clients):
        #    Vloss,cur,cur_apr = evaluate_models_test(k, Loaders, global_model, criterion, device)
        #    AUC=AUC+cur

        #G=AUC/num_clients
        #if G>best:
        #torch.save(global_model, './trained_models/prop/global_model')
        #best=G


"""
ef_lr_ = {}
            keyz = list(res.metrics.keys())
            for k in keyz:
                if k.startswith("ef_lr"):
                    ki = int(k.split("_")[-1])
                    ef_lr_[ki] = res.metrics.pop(k,None)
            ef_lr = []
            for i in range(len(ef_lr_)):
                ef_lr.append(loads(ef_lr_[i]))#np.frombuffer(ef_lr_[i], dtype=np.float32))
            
            if self.lrx is not None:
                if type(self.lrx) in (tuple,list):
                    lrx = 1.0
                    for k,v in self.lrx:
                        if server_round >= k:
                            lrx = v
                else:
                    lrx = self.lrx 
                update_gradients = [lrx * u for u in update_gradients]"""