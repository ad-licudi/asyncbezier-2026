from typing import Optional, Iterator
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.optim import Optimizer
from torch.nn import Parameter

from flwr_async.server.strategy.parameterise import (
    fixed_epochs,
    SequentialConfiguration,
    fixed_mu,
    fixed_lr
)
from flwr_async.server.strategy.preprocessing import (
    staleness_decay,
    hessian_delay_correct,
    SequentialWeighting,
    proportion_weighting,
)
from flwr_async.server.strategy.staleness import euclidean_staleness
from flwr_async.server.strategy.asgd import AdjustmentFunction, WeightingFunction, ConfigurationFunction, StalenessFunction
from flwr_async.client.async_client import Criterion
from typing import Iterator
from collections.abc import Callable
from torch.optim import Optimizer
from torch.nn import Parameter

def adam_factory(params):
    return torch.optim.Adam(params)

OptimizerFactory = Callable[[Iterator[Parameter]], Optimizer]

@dataclass(kw_only=True)
class Method:
    name:                 str
    optimizer:            OptimizerFactory
    criterion_override:   Optional[Criterion]             = None
    update_history_len:   int                             = 0
    patience:             int                             = 50
    preprocessing_method: Optional[AdjustmentFunction]    = None
    adjustment_method:    Optional[AdjustmentFunction]    = None
    weighting_method:     Optional[WeightingFunction]     = None
    config_method:        Optional[ConfigurationFunction] = None
    staleness_method:     Optional[StalenessFunction]     = None
    dc_trust_grad:        bool                            = False
    dc_ortho_correct:     bool                            = False
    dc_ortho_threshold:   float                           = 0

@dataclass(kw_only=True)
class FedModeVariant(Method):
    bez_optimizer:    OptimizerFactory
    sampled_points:   int   = 10
    vertex_weighting: float = 1.0
    bezier_agg:       bool  = True
    agg_points:       bool  = True
    useval:           bool  = True
    online:           bool  = True
    bez_epochs:       int   = 3
    # these options are not used for now
    freeform:         bool  = False
    maxpool:          bool  = False
    interleaving:     bool  = False
    decouple:         bool  = False
    linear:           bool  = False

class MethodFactory:
    def __init__(self, name, F, defaults):
        self.name = name
        self.F = F
        self.defaults = defaults
    
    def __call__(self, hypers = {}):
        for k in self.defaults:
            if k not in hypers: hypers[k] = self.defaults[k]
        
        return self.F(hypers, self.name), hypers
    
FedAsync = MethodFactory(
    "FedAsync", lambda hypers,name : Method(
        name      = name,
        optimizer = adam_factory,
        weighting_method=SequentialWeighting([
            proportion_weighting(total_batches=hypers["total_batches"], mult=hypers["eta_g"]),
        ]),
        dc_trust_grad=False,
        dc_ortho_correct=False,
        config_method=SequentialConfiguration([
            fixed_mu(hypers["mu"]),
            fixed_lr(hypers["lr"]),
            fixed_epochs(hypers["epochs"]),
        ])
    ), defaults = {
        "total_batches": 354 * 4,
        "eta_g": 1.0,
        "epochs": 2,
        "bez_epochs": 1,
        "lr": 0.001,
        "mu": 0.01,
        "swa_threshold": None,
        "swa_period": 30
    }

)
FedOrtho = MethodFactory(
    "FedOrtho", lambda hypers,name : Method(
        name      = name,
        optimizer = adam_factory,
        weighting_method=SequentialWeighting([
            proportion_weighting(total_batches=hypers["total_batches"], mult=hypers["eta_g"]),
        ]),
        dc_trust_grad=True,
        dc_ortho_correct=True,
        dc_ortho_threshold=100,
        config_method=SequentialConfiguration([
            fixed_mu(hypers["mu"]),
            fixed_lr(hypers["lr"]),
            fixed_epochs(hypers["epochs"]),
        ])
    ), defaults = {
        "total_batches": 354 * 4,
        "eta_g": 1.0,
        "epochs": 2,
        "bez_epochs": 1,
        "lr": 0.001,
        "mu": 0.01
    }

)
FedBuff = MethodFactory(
    "FedBuff", lambda hypers,name : Method(
        name      = name,
        optimizer = adam_factory,
        weighting_method=SequentialWeighting([
            proportion_weighting(total_batches=hypers["total_batches"], mult=hypers["eta_g"]),
        ]),
        dc_trust_grad=True,
        dc_ortho_correct=False,
        config_method=SequentialConfiguration([
            fixed_mu(hypers["mu"]),
            fixed_lr(hypers["lr"]),
            fixed_epochs(hypers["epochs"]),
        ])
    ), defaults = {
        "total_batches": 354 * 4,
        "eta_g": 1.0,
        "epochs": 2,
        "bez_epochs": 1,
        "lr": 0.001,
        "mu": 0.01,
        "buffer_length": 10
    }

)
def dcasgd_factory(lambda_0):
    return (
        lambda strategy, server_round, update_gradients, params, client, res : 
        hessian_delay_correct(strategy, server_round, update_gradients, params, client, res, lambda_0)
    )

DC_ASGD = MethodFactory(
    "DC-ASGD", lambda hypers,name : Method(
        name      = name,
        optimizer = adam_factory,
        weighting_method=SequentialWeighting([
            proportion_weighting(total_batches=hypers["total_batches"], mult=hypers["eta_g"]),
            #dominance_penalty
        ]),
        adjustment_method=dcasgd_factory(hypers["lambda_0"]),
        dc_trust_grad=True,
        dc_ortho_correct=False,
        config_method=SequentialConfiguration([
            fixed_mu(hypers["mu"]),
            fixed_lr(hypers["lr"]),
            fixed_epochs(hypers["epochs"]),
        ])
    ), defaults = {
        "total_batches": 354 * 4,
        "eta_g": 1.0,
        "epochs": 2,
        "bez_epochs": 1,
        "lr": 0.001,
        "mu": 0.01,
        "lambda_0": 2.0
    }

)
FedGS = MethodFactory(
    "FedGS", lambda hypers,name : Method(
        name      = name,
        optimizer = adam_factory,
        weighting_method=SequentialWeighting([
            proportion_weighting(total_batches=hypers["total_batches"], mult=hypers["eta_g"]),
            #dominance_penalty
        ]),
        dc_trust_grad=True,
        dc_ortho_correct=True,
        dc_ortho_threshold=0,
        config_method=SequentialConfiguration([
            fixed_mu(hypers["mu"]),
            fixed_lr(hypers["lr"]),
            fixed_epochs(hypers["epochs"]),
        ])
    ), defaults = {
        "total_batches": 354 * 4,
        "eta_g": 1.0,
        "epochs": 2,
        "bez_epochs": 1,
        "lr": 0.001,
        "mu": 0.01,
        "lambda_0": 2.0
    }

)
from flwr_async.server.strategy.parameterise import staleness_adapt_epochs
AsyncFedED = MethodFactory(
    "AsyncFedED", lambda hypers,name : Method(
        name      = name,
        optimizer = adam_factory,
        weighting_method=SequentialWeighting([
            proportion_weighting(total_batches=hypers["total_batches"], mult=hypers["eta_g"]),
            staleness_decay()
            #dominance_penalty
        ]),
        dc_trust_grad=True,
        dc_ortho_correct=False,
        staleness_method=euclidean_staleness,
        config_method=SequentialConfiguration([
            fixed_mu(hypers["mu"]),
            fixed_lr(hypers["lr"]),
            fixed_epochs(2),
            staleness_adapt_epochs(1.0),
        ])
    ), defaults = {
        "total_batches": 354 * 4,
        "eta_g": 1.0,
        "epochs": 2,
        "bez_epochs": 1,
        "lr": 0.001,
        "mu": 0.01
    }

)
GSAsyncBezierED = MethodFactory(
    "GSAsyncBezierED", lambda hypers,name : FedModeVariant(
        name      = name,
        optimizer = adam_factory,
        bez_epochs=hypers["bez_epochs"],
        bez_optimizer = torch.optim.Adam,
        dc_trust_grad=True,
        dc_ortho_correct=True,
        dc_ortho_threshold=0,
        weighting_method=SequentialWeighting([
            proportion_weighting(total_batches=hypers["total_batches"], mult=hypers["eta_g"]),
            staleness_decay()
        ]),
        staleness_method=euclidean_staleness,
        config_method=SequentialConfiguration([
            fixed_mu(hypers["mu"]),
            fixed_lr(hypers["lr"]),
            fixed_epochs(hypers["epochs"])
        ]),
    ), defaults = {
        "total_batches": 354 * 2,
        "eta_g": 3.5,
        "epochs": 2,
        "bez_epochs": 2,
        "lr": 0.001,
        "mu": 0.01,
        "rotate": False
    }
)
OrthoAsyncBezier = MethodFactory(
    "OrthoAsyncBezier", lambda hypers,name : FedModeVariant(
        name      = name,
        optimizer = adam_factory,
        bez_epochs=hypers["bez_epochs"],
        bez_optimizer = torch.optim.Adam,
        dc_trust_grad=True,
        dc_ortho_correct=True,
        dc_ortho_threshold=100,
        weighting_method=SequentialWeighting([
            proportion_weighting(total_batches=hypers["total_batches"], mult=hypers["eta_g"]),
        ]),
        config_method=SequentialConfiguration([
            fixed_mu(hypers["mu"]),
            fixed_lr(hypers["lr"]),
            fixed_epochs(hypers["epochs"])
        ]),
    ), defaults = {
        "total_batches": 354 * 2,
        "eta_g": 3.5,
        "epochs": 2,
        "bez_epochs": 2,
        "lr": 0.001,
        "mu": 0.01,
        "rotate": False
    }
)
OrthoAsyncBezierED = MethodFactory(
    "OrthoAsyncBezierED", lambda hypers,name : FedModeVariant(
        name      = name,
        optimizer = adam_factory,
        bez_epochs=hypers["bez_epochs"],
        bez_optimizer = torch.optim.Adam,
        dc_trust_grad=True,
        dc_ortho_correct=True,
        dc_ortho_threshold=100,
        weighting_method=SequentialWeighting([
            proportion_weighting(total_batches=hypers["total_batches"], mult=hypers["eta_g"]),
            staleness_decay()
        ]),
        staleness_method=euclidean_staleness,
        config_method=SequentialConfiguration([
            fixed_mu(hypers["mu"]),
            fixed_lr(hypers["lr"]),
            fixed_epochs(hypers["epochs"])
        ]),
    ), defaults = {
        "total_batches": 354 * 2,
        "eta_g": 3.5,
        "epochs": 2,
        "bez_epochs": 2,
        "lr": 0.001,
        "mu": 0.01,
        "rotate": False
    }
)
GSAsyncBezier = MethodFactory(
    "GSAsyncBezier", lambda hypers,name : FedModeVariant(
        name      = name,
        optimizer = adam_factory,
        bez_epochs=hypers["bez_epochs"],
        bez_optimizer = torch.optim.Adam,
        dc_trust_grad=True,
        dc_ortho_correct=True,
        dc_ortho_threshold=0,
        weighting_method=SequentialWeighting([
            proportion_weighting(total_batches=hypers["total_batches"], mult=hypers["eta_g"]),
        ]),
        config_method=SequentialConfiguration([
            fixed_mu(hypers["mu"]),
            fixed_lr(hypers["lr"]),
            fixed_epochs(hypers["epochs"])
        ]),
    ), defaults = {
        "total_batches": 354 * 2,
        "eta_g": 3.5,
        "epochs": 2,
        "bez_epochs": 2,
        "lr": 0.001,
        "mu": 0.01,
        "swa_threshold": None,
        "swa_period": 30,
        "rotate": False
    }
)
