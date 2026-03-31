
from typing import Dict, Tuple

from flwr.common import (
    FitRes,
    NDArrays,
    Scalar,
)
import pickle
from flwr.server.client_proxy import ClientProxy
from collections.abc import Callable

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


from dataclasses import dataclass,field
from pickle import dump, load
from typing import Any
def dict_factory():
    return {}
@dataclass
class Checkpoint:
    run_id: str
    models: dict[str, Any] = field(default_factory=dict_factory)
    metadata: dict[str, Any] = field(default_factory=dict_factory)

    @classmethod
    def from_pickled(cls, dat):
        return cls(
            dat[0], dat[1], dat[2]
        )
    
    def to_pickleable(self):
        return self.run_id, self.models, self.metadata
    

import os
from collections import defaultdict
class CheckpointManager:
    def __init__(self):
        self.continuation_of = [None]
        self.continuation_step = [None]
        self.servers = []

    def _run_picker(self, dataset = None, strategy = None, run_id = None, step = None):
        if strategy is None:
            strategy = run_id.split('_')[0][:-4]

        runs = self.list_runs(dataset, strategy)
        if run_id is None: 
            keys = sorted(runs.keys())
            run_id = keys[-1]

        if step is None:
            step, client = runs[run_id][0], runs[run_id][1]
        else:
            client = self.get_client(dataset, run_id, step)
            assert client is not None, "Specified step could not be found!"
        return run_id, step, client

    def get_client(self, dataset, run_id, step):
        fnames = sorted(os.listdir(f"model_checkpoints/{dataset}"))
        for fname in fnames:
            toks = fname.split("_")
            if len(toks) < 7: continue
            if run_id == '_'.join(toks[:-2]) and int(toks[-2]) == step:
                return int(toks[-1])
        return None
    
    def list_runs(self, dataset, strategy):
        fnames = sorted(os.listdir(f"model_checkpoints/{dataset}"))
        runs = defaultdict(list)
        for fname in fnames:
            toks = fname.split("_")
            if len(toks) < 7: continue

            if toks[0][:-4] == strategy:
                run_id = '_'.join(toks[:-2])
                step = int(toks[-2])
                client_id = int(toks[-1])

                runs[run_id].append((step, client_id))
        for run_id in runs:
            steps = sorted(runs[run_id])
            runs[run_id] = steps[-1]
        return runs

    def get_checkpoint(self, dataset = None, strategy = None, run_id = None, step = None) -> Checkpoint:
        assert dataset is not None, "Must specify dataset of checkpoint!"
        assert ((strategy is not None) or (run_id is not None)), "Must specify run_id or at least strategy!"
        run_id, step, client = self._run_picker(dataset, strategy, run_id, step)

        print (f"CHOOSING STARTING PT {dataset}/{run_id}_{step}_{client}")
        with open(f"model_checkpoints/{dataset}/{run_id}_{step}_{client}", "rb") as f:
                cp = pickle.load(f)
        
        return cp

    def load_starting_point(self, dataset = None, strategy = None, run_id = None, step = None):
        cp = self.get_checkpoint(dataset, strategy, run_id, step)
        run_id,step,client = cp.run_id,cp.server_round,cp.partition_id

        print ("STARTING POINT LOADED!")
        self.continuation_of[0] = run_id
        self.continuation_step[0] = step
        print ("SERVERS WATCHING", self.servers)
        print (self.continuation_of[0], self.continuation_step[0])

        return cp.new_global

    def get_old_global(self):
        pass

    def save_checkpoint(self, cp: Checkpoint):
        print ("SAVING CHECKPOINT")
        print (self.continuation_of[0], self.continuation_step[0])
        print ("CP MGR HAS THE FOLLOWING SERVERS LISTENING", self.servers)
        cp.continuation_of = self.continuation_of[0]
        cp.continuation_step = self.continuation_step[0]
        if cp.continuation_step is not None and cp.continuation_of is not None:
            start = self.get_checkpoint(cp.dataset_name, run_id = self.continuation_of[0], step = self.continuation_step[0])
            prev_rounds = start.cum_rounds if start.cum_rounds is not None else start.server_round
        else: prev_rounds = 0
        cp.cum_rounds = prev_rounds + cp.server_round
        cp.save()

    def register_server(self,id):
        self.servers.append(id)
