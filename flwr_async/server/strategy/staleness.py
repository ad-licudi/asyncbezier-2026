
from flwr.common import (
    FitRes,
    NDArrays
)

from .asgd import ASGD

from logging import INFO, WARN, DEBUG #type: ignore
from flwr.common.logger import log    #type: ignore
from flwr.server.client_proxy import ClientProxy

import numpy as np
def euclidean_staleness(strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes) -> float:
    if client.cid in strategy.old_models and server_round > 20:
        flattened_old = np.concatenate([p.flatten() for p in strategy.old_models[client.cid]])
        flattened_new = np.concatenate([p.flatten() for p in params])
        dist_term = np.linalg.norm(flattened_old - flattened_new)
        denom = np.linalg.norm(np.concatenate([p.flatten() for p in update_gradients]))
        computed_staleness = float(denom / (dist_term + 1e-5))
        print (f"[{client.cid}] COMPUTING EUCLIDEAN STALENESS: dist={dist_term}, denom={denom}, comp_weight={computed_staleness}")
        print (f"[{client.cid}] STALENESS WEIGHTING COMPUTED: {computed_staleness}")
        return computed_staleness
        #update_gradients = [self.client_staleness[client.cid] * p for p in update_gradients]
    else:
        return 1

def delay_staleness(strategy: ASGD, server_round: int, update_gradients: NDArrays, params: NDArrays, client: ClientProxy, res: FitRes) -> float:
    received_at = int(res.metrics["received_at"])
    return server_round - received_at