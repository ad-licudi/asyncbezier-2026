from .asgd import ASGD, ConfigurationFunction
from typing import Dict, Tuple
import numpy as np
from flwr.common import Number, Scalar

def sigmoid(x: Number) -> Number:
    return 1 / (1 + np.exp(-x))

class SequentialConfiguration:
    def __init__(self, adapters: list[ConfigurationFunction]):
        self.adapters = adapters
    
    def __call__(self, strategy: ASGD, server_round: int, config: Dict[str, Scalar], client_id: str) -> Dict[str, Scalar]:
        for f in self.adapters:
            config = f(strategy, server_round, config, client_id)
        return config

class fixed_epochs:
    def __init__(self, base_local_epochs: int = 1):
        self.base_local_epochs = base_local_epochs
    
    def __call__(self, strategy: ASGD, server_round: int, config: Dict[str, Scalar], client_id: str) -> Dict[str, Scalar]:
        if client_id not in strategy.client_local_epochs:
            strategy.client_local_epochs[client_id] = self.base_local_epochs
        config["local_epochs"] = self.base_local_epochs#strategy.client_local_epochs[client_id]
        return config 

class fixed_batches:
    def __init__(self, base_local_batches: int = 36):
        self.base_local_batches = base_local_batches
    
    def __call__(self, strategy: ASGD, server_round: int, config: Dict[str, Scalar], client_id: str) -> Dict[str, Scalar]:
        config["local_batches"] = self.base_local_batches
        return config 

class size_adapt_epochs:
    def __init__(self, target_local_batches: int = 36, base_local_epochs: int = 1):
        self.target_local_batches = target_local_batches
        self.base_local_epochs = base_local_epochs
    
    def __call__(self, strategy: ASGD, server_round: int, config: Dict[str, Scalar], client_id: str) -> Dict[str, Scalar]:
        if client_id in strategy.local_batches:
            strategy.client_local_epochs[client_id] = self.target_local_batches // strategy.local_batches[client_id]
        else:
            strategy.client_local_epochs[client_id] = self.base_local_epochs
        config["local_epochs"] = strategy.client_local_epochs[client_id]
        return config 


class staleness_adapt_epochs:
    def __init__(self, staleness_target: float, staleness_lr: float = 1.0, staleness_exp: float = 1.0):
        self.staleness_target = staleness_target
        self.staleness_lr = staleness_lr
        self.staleness_exp = staleness_exp
    
    def __call__(self, strategy: ASGD, server_round: int, config: Dict[str, Scalar], client_id: str) -> Dict[str, Scalar]:
        print ("MAYBE STALENESSING?")
        if client_id in strategy.client_staleness:
            s,le = 1/max(1e-6,strategy.client_staleness[client_id]), strategy.client_local_epochs[client_id]
            delt = int(np.round((self.staleness_target - s) * self.staleness_lr, 0))
            strategy.client_local_epochs[client_id] = max(1, le + delt)
            print (f"[{client_id}] Trained for {le}, led to staleness {s}, adjusted to {strategy.client_local_epochs[client_id]}")
        else:
            print ("SKIPPED STALENESS")

        config["local_epochs"] = strategy.client_local_epochs[client_id]
        return config        

class size_adapt_mu:
    def __init__(self, denom: float, mult: float, exp: float = 2.0):
        self.denom, self.mult, self.exp = denom, mult, exp
    
    def __call__(self, strategy: ASGD, server_round: int, config: Dict[str, Scalar], client_id: str) -> Dict[str, Scalar]:
        if client_id in strategy.local_batches:
                lbs = strategy.local_batches[client_id]
                config["proximal_mu"] = self.mult * np.power(1 - sigmoid(lbs / self.denom), self.exp)
        return config 

class fixed_mu:
    def __init__(self, mu: float):
        self.mu = mu
    
    def __call__(self, strategy: ASGD, server_round: int, config: Dict[str, Scalar], client_id: str) -> Dict[str, Scalar]:
        config["proximal_mu"] = self.mu
        return config 

class regime_lr:
    def __init__(self, lrs: list[Tuple[int, float]]):
        self.lrs = lrs
    
    def __call__(self, strategy: ASGD, server_round: int, config: Dict[str, Scalar], client_id: str) -> Dict[str, Scalar]:
        for k,v in self.lrs:
            if server_round > k:
                config["lr"] = v
        return config 
    
class fixed_lr:
    def __init__(self, lr: float):
        self.lr = lr
    
    def __call__(self, strategy: ASGD, server_round: int, config: Dict[str, Scalar], client_id: str) -> Dict[str, Scalar]:
        config["lr"] = self.lr
        return config 