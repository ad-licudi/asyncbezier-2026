"""
Implements the same interface as the base History class but input and output types are different and
more useful for the async setting.
"""

from typing import Dict
from flwr.common.typing import Scalar
from typing import Tuple, Optional
from threading import Lock, RLock
import pickle
import os

PickledHistory = Tuple[
    dict[str, list[tuple[int, float]]],
    dict[str, dict[str, list[tuple[int, Scalar]]]],
    dict[str, dict[str, list[tuple[int, Scalar]]]],
    list[tuple[int, float]],
    dict[str, list[tuple[int, Scalar]]]
]
import numpy as np
class AsyncHistory():

    def __init__(self, from_pickle: Optional[PickledHistory] = None, scenario:str="TMP",method: str = 'TMP', run_id: str = 'TMP') -> None:
        self.losses_distributed: dict[str, list[tuple[int, float]]] = {}
        self.metrics_distributed_fit: dict[str, dict[str, list[tuple[int, Scalar]]]] = {}
        self.metrics_distributed: dict[str, dict[str, list[tuple[int, Scalar]]]] = {}

        self.losses_centralized: list[tuple[int, float]] = []
        self.metrics_centralized: dict[str, list[tuple[int, Scalar]]] = {}
        if from_pickle is not None:
            self.losses_distributed, self.metrics_distributed_fit, self.metrics_distributed, self.losses_centralized, self.metrics_centralized = from_pickle

        self.distributed_lock = RLock()
        self.run_id = run_id
        self.scenario = scenario
        self.method = method

    def to_pickleable(self):
        return self.losses_distributed, self.metrics_distributed_fit, self.metrics_distributed, self.losses_centralized, self.metrics_centralized

    def add_metrics_distributed_fit(
        self, server_round: int, client_id: str, metrics: Dict[str, Scalar]
    ) -> None:
        """Add metrics entries (from distributed fit)."""
        with self.distributed_lock:
            for key in metrics:
                if key not in self.metrics_distributed_fit:
                    self.metrics_distributed_fit[key] = {}
                if client_id not in self.metrics_distributed_fit[key]:
                    self.metrics_distributed_fit[key][client_id] = []
                if type(metrics[key]) == bytes: metrics[key] = np.frombuffer(metrics[key])
                self.metrics_distributed_fit[key][client_id].append((server_round, metrics[key]))
            self.save()

    def add_loss_distributed(
        self, server_round: int, client_id: str, loss: float
    ) -> None:
        """Add loss entries (from distributed evaluation)."""
        with self.distributed_lock:
            if client_id not in self.losses_distributed:
                self.losses_distributed[client_id] = []
            self.losses_distributed[client_id].append((server_round, loss))
            self.save()
    
    def add_metrics_distributed(
        self, server_round: int,  client_id: str, metrics: Dict[str, Scalar]
    ) -> None:
        """Add metrics entries (from distributed evaluation)."""
        with self.distributed_lock:
            for key in metrics:
                if key not in self.metrics_distributed:
                    self.metrics_distributed[key] = {}
                if client_id not in self.metrics_distributed[key]:
                    self.metrics_distributed[key][client_id] = []
                if type(metrics[key]) == bytes: metrics[key] = np.frombuffer(metrics[key])
                self.metrics_distributed[key][client_id].append((server_round, metrics[key]))
            self.save()

    def add_loss_centralized(self, server_round: int, loss: float) -> None:
        """Add loss entries (from centralized evaluation)."""
        self.losses_centralized.append((server_round, loss))
        self.save()

    def add_metrics_centralized(
        self, server_round: int, metrics: dict[str, Scalar]
    ) -> None:
        """Add metrics entries (from centralized evaluation)."""
        for key in metrics:
            # if not (isinstance(metrics[key], float) or isinstance(metrics[key], int)):
            #     continue  # ignore non-numeric key/value pairs
            if key not in self.metrics_centralized:
                self.metrics_centralized[key] = []
            if type(metrics[key]) == bytes: metrics[key] = np.frombuffer(metrics[key])
            self.metrics_centralized[key].append((server_round, metrics[key]))
        self.save()
    
    def save(self):
        #print ("!!!!!! SAVING TO", f"traces/{self.scenario}/{self.method}/histories/{self.run_id}_.pkl")
        with self.distributed_lock:
            with open(f"traces/{self.scenario}/{self.method}/histories/{self.run_id}_.pkl", "wb") as f:
                #print ("SAVIND", self.to_pickleable())
                pickle.dump(self.to_pickleable(), f)
            #print ("!!!!!! SAVED TO", f"traces/{self.scenario}/{self.method}/histories/{self.run_id}_.pkl")
            os.replace(f"traces/{self.scenario}/{self.method}/histories/{self.run_id}_.pkl",f"traces/{self.scenario}/{self.method}/histories/{self.run_id}.pkl")
