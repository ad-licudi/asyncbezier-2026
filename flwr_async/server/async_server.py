# Copyright 2020 Flower Labs GmbH. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Flower server."""

# TODO: add centralised evaluation rounds

import concurrent.futures
import io
import timeit
from copy import deepcopy

import heapq
from time import sleep, time
from logging import INFO, WARN, DEBUG
from typing import Optional, Union

from flwr.common import (
    Code,
    DisconnectRes,
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    Parameters,
    ReconnectIns,
    Scalar,
    
)

from threading import Lock, RLock
from flwr.common.logger import log
from flwr.common.typing import GetParametersIns
from flwr.server.client_proxy import ClientProxy
#from flwr.server.strategy import FedAvg, Strategy

from .strategy.async_strategy import AsyncStrategy
from flwr.server.server_config import ServerConfig
from .async_history import AsyncHistory
from .async_client_manager import AsyncClientManager, SimpleAsyncClientManager

FitResultsAndFailures = tuple[
    list[tuple[ClientProxy, FitRes]],
    list[Union[tuple[ClientProxy, FitRes], BaseException]],
]
EvaluateResultsAndFailures = tuple[
    list[tuple[ClientProxy, EvaluateRes]],
    list[Union[tuple[ClientProxy, EvaluateRes], BaseException]],
]
ReconnectResultsAndFailures = tuple[
    list[tuple[ClientProxy, DisconnectRes]],
    list[Union[tuple[ClientProxy, DisconnectRes], BaseException]],
]


from collections.abc import Callable
from typing import Dict,Any,Tuple

PatienceFunction = Callable[
    [int, int, Dict[str, Scalar]],
    int
]

from abc import ABC, abstractmethod

import random
DoneCallback = Callable[[concurrent.futures.Future[Any]], object]
TaskSpec = Tuple[Any, DoneCallback, Any, Any]

class SemiSynchronousScheduler:
    def __init__(self, executor: concurrent.futures.ThreadPoolExecutor, devices: int):
        self.executor, self.num_devices = executor, len(devices)
        self.devices = devices
        self.task_queue: list[Tuple[float, TaskSpec]] = []
        self.priorities: list[float] = []
        self.lock = Lock()
        self.num_available = len(devices)
        self.submitted_ctr = 0
        self.available = [True] * self.num_devices
        self.is_shutdown = False
        self.task_map = {}
        self.ct_idx = 0

    def _choose_next_task(self):
        if (len(self.task_queue) == 0): return
        ctime = int(time())
        
        a = random.random()
        pn = 30
        for i in range(30):
            a -= (30 - i)/465
            if a < 0: 
                pn = i; break 
        pn = min(pn, len(self.task_queue) - 1)
        to_push = []
        for _ in range(pn): to_push.append(heapq.heappop(self.task_queue))
        p,ts,t_idx = heapq.heappop(self.task_queue)
        for e in to_push: heapq.heappush(self.task_queue, e)

        t = self.task_map.pop(t_idx)
        log(INFO, f"CHOOSING TASK WITH PRIORITY {p} HAVING WAITED {int(ctime - ts)}. QUEUE ELT {pn}")
        self._submit_spec(t)

        
    def _enqueue(self, priority: float, t: TaskSpec):
        self.ct_idx += 1
        self.task_map[self.ct_idx] = t
        heapq.heappush(self.task_queue, (priority,int(time()),self.ct_idx))
        #self.task_queue.append((int(time()),t))
        #self.priorities.append(priority)
    def finish_task(self, device_idx):
        with self.lock:
            print ("FINISHING A TASK!")
            assert self.num_available < self.num_devices
            assert not self.available[device_idx]
            self.available[device_idx] = True
            self.num_available += 1
            self._choose_next_task()

    def _submit(self, fn: Any, callback: DoneCallback, *args: Any, **kwargs: Any):
        assert self.num_available > 0
        if self.is_shutdown: return None

        dev_idx = -1
        for idx in range(len(self.available)):
            if self.available[idx]:
                dev_idx = idx
                break
        assert dev_idx >= 0

        assert self.available[dev_idx]
        self.submitted_ctr += 1
        self.num_available -= 1
        self.available[dev_idx] = False

        kwargs["dev_name"] = self.devices[dev_idx]
        ftr = self.executor.submit(fn, *args, **kwargs)
        def cb(ftr: concurrent.futures.Future[Any]):
            callback(ftr)
            self.finish_task(dev_idx)
        ftr.add_done_callback(cb)
        return ftr
    
    def _submit_spec(self, t: TaskSpec):
        fn, callback, args, kwargs = t
        return self._submit(fn, callback, *args, **kwargs)
    
    def submit(self, priority: float, fn: Any, callback: DoneCallback, *args: Any, **kwargs: Any) -> Optional[concurrent.futures.Future[Any]]:
        with self.lock:
            if self.is_shutdown:
                raise RuntimeError("Cannot submit new tasks after executor shutdown!")
            
            if self.num_available > 0:
                print (f"ALLOWING TASK TO START IMMEDIATELY AS THERE ARE IDLE DEVICES...")
                return self._submit(fn, callback, *args, **kwargs)
            else:
                print (f"QUEUEING TASK WITH PRIORITY {priority}...")
                self._enqueue(priority, (fn, callback, args, kwargs))
                return None

    def shutdown(self, wait: bool = True, cancel_futures: bool = False):
        with self.lock:
            self.is_shutdown = True
        self.executor.shutdown(wait, cancel_futures = cancel_futures)

class PatienceHandler(ABC):
    @abstractmethod
    def __call__(self, patience: int, server_round: int, metrics: Dict[str, Scalar]) -> int:
        pass

    @abstractmethod
    def get_best(self) -> float:
        pass
import numpy as np
class MetricPatience(PatienceHandler):
    def __init__(self, metric: str, maximize: bool = False, init: int = 50):
        self.metric, self.init = metric, init
        self.is_better: Callable[[Any,Any],bool] = (lambda best,cur : np.any(cur > best)) if maximize else (lambda cur,best : np.any(cur < best))
        self.best = -1e6 if maximize else 1e6
        self.seen_any = False
    
    def __call__(self, patience: int, server_round: int, metrics: Dict[str, Scalar]) -> int:
        if not self.seen_any: 
            patience = self.init
            self.seen_any = True 

        if self.metric in metrics:
            if type(metrics[self.metric]) == bytes:
                val = np.frombuffer(metrics[self.metric])
            else:
                val = np.array([float(metrics[self.metric])])
            if self.is_better(self.best, val):
                self.best = val
                patience = self.init
            else:
                patience -= 1
        return patience

    def get_best(self) -> float:
        return self.best
    

class AsyncServer:
    """Flower server."""

    def __init__(
        self,
        *,
        client_manager: AsyncClientManager,
        strategy: AsyncStrategy,
        waiting_interval: int = 15,
        eval_steps: int = -1,
        patience_handler: Optional[PatienceHandler] = None,
        fail_with_client: bool = False,
        devices: list[str] = [],
        run_id: Optional[str] = None,
        scenario_name: str = "TMP",
        method_name: str = "TMP"
    ) -> None:
        self._client_manager: AsyncClientManager = client_manager
        self.parameters: Parameters = Parameters(
            tensors=[], tensor_type="numpy.ndarray"
        )
        self.strategy: AsyncStrategy = strategy
        self.max_workers: Optional[int] = 10
        self.waiting_interval: int = waiting_interval
        self.param_lock = Lock()
        self.in_training = False
        self.eval_steps: int = eval_steps
        self.patience_handler = patience_handler
        self.fail_with_client = fail_with_client
        self.history: AsyncHistory
        self.devices = devices
        self.run_id = run_id
        self.scenario_name, self.method_name = scenario_name, method_name

    def set_max_workers(self, max_workers: Optional[int]) -> None:
        """[UNCHANGED] Set the max_workers used by ThreadPoolExecutor."""
        self.max_workers = max_workers

    def set_strategy(self, strategy: AsyncStrategy) -> None:
        """[UNCHANGED albeit Strategy => AsyncStrategy] Replace server strategy."""
        self.strategy = strategy

    def client_manager(self) -> AsyncClientManager:
        """[UNCHANGED albeit ClientManager => AsyncClientManager] Return ClientManager."""
        return self._client_manager
    
    def update_params(self, new_params: Parameters):
        """[NEW in order to handle multithreading]"""
        
        self.server_steps += 1
        if self.server_steps > self.max_steps:
            self.in_training = False
        self.parameters = new_params
        self.strategy.set_current_parameters(self.server_steps, new_params)

    # pylint: disable=too-many-locals
    def fit(self, num_rounds: int, timeout: Optional[float], by_time: bool = False) -> tuple[AsyncHistory, float]:
        """[MAJOR CHANGES - primarily that fit_rounds are now triggered from the callback
            instead of from within this function]

            Run federated averaging for a number of rounds."""
        self.history = AsyncHistory(run_id = self.run_id, method = self.method_name, scenario=self.scenario_name)

        # Initialize parameters
        log(INFO, "[INIT]")
        self.parameters = self._get_initial_parameters(server_round=0, timeout=timeout)
        self.strategy.set_current_parameters(0, self.parameters)
        log(INFO, "Starting evaluation of initial global parameters")
        res = self.strategy.evaluate(0, parameters=self.parameters)
        if res is not None:
            log(
                INFO,
                "initial parameters (loss, other metrics): %s, %s",
                res[0],
                res[1],
            )

            self.history.add_loss_centralized(server_round=0, loss=res[0])
            self.history.add_metrics_centralized(server_round=0, metrics=res[1])
        else:
            log(INFO, "Evaluation returned no results (`None`)")


        # TODO: either num_rounds or total_time
        self.server_steps = 0
        self.server_round = 0
        self.num_clients  = self._client_manager.num_available()
        if by_time:
            self.max_steps = -1
            self.max_time  = num_rounds
        else:
            self.max_steps = num_rounds * self.num_clients
        self.in_training  = True

        start_time = timeit.default_timer()
        tp_executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers)
        self.executor = SemiSynchronousScheduler(tp_executor, self.devices)
        executor = self.executor

        log(INFO, "[ SUCCESSFUL HOTSWAP 2 Beginning federated training... ]")

        client_instructions = self.strategy.configure_fit(
            server_round=self.server_steps,
            parameters=self.parameters,
            client_manager=self._client_manager,
        )

        if not client_instructions:
            log(INFO, "configure_fit: no clients selected, cancel")
            return self.history, 0.0
        
        log(
            INFO,
            "configure_fit: strategy sampled %s clients (out of %s)",
            len(client_instructions),
            self._client_manager.num_available(),
        )

        # Dispatch clients to begin async training
        fit_clients_async(
            server=self,
            executor=executor,
            client_instructions=client_instructions,
            max_workers=self.max_workers,
            timeout=timeout,
            group_id=self.server_steps,
        )

        patience = 1
        last_eval_step = 0
        while self.in_training:
            sleep(self.waiting_interval)
            if by_time and time() - start_time > self.max_time:
                self.in_training = False

            if self.server_steps - last_eval_step < 5:
                log(DEBUG, "Waiting for 5 client updates before new eval...")
                continue

            with self.param_lock:
                ev_res = self.strategy.evaluate(self.server_steps, deepcopy(self.parameters))
                last_eval_step = self.server_steps
            if ev_res is not None:
                loss, metrics = ev_res
                
                metrics["loss"] = loss
                if self.patience_handler is not None:
                    patience = self.patience_handler(patience, self.server_steps, metrics)

                    if patience <= 0:
                        self.in_training = False
                        log(INFO, f"Early stopping from centralised evaluation at step {self.server_steps}. Best: {self.patience_handler.get_best()}!")
                        break
                # TODO integrate the history watcher
                tpm = {}
                for k in metrics:
                    if type(metrics[k]) == bytes: tpm[k] = np.frombuffer(metrics[k])
                    else: tpm[k] = metrics[k]
                log(INFO, f"[CENTRAL EVAL] Step: {self.server_steps} Loss: {loss}, Metrics: {tpm}, Patience: {patience}")
                self.history.add_loss_centralized(server_round=self.server_steps, loss=loss)
                self.history.add_metrics_centralized(server_round=self.server_steps, metrics=metrics)
            else:
                log(DEBUG, "No centralised evaluation defined, skipping...")


        executor.shutdown(wait=True, cancel_futures=True)
        end_time = timeit.default_timer()
        elapsed = end_time - start_time
        if self.patience_handler is not None:
            log(INFO, f"FL finished in {elapsed}, best: metric {self.patience_handler.get_best()}")
        else:
            log(INFO, f"FL finished in {elapsed}")
        return self.history, elapsed

    def disconnect_all_clients(self, timeout: Optional[float]) -> None:
        """[UNCHANGED] Send shutdown signal to all clients."""
        all_clients = self._client_manager.all()
        clients = [all_clients[k] for k in all_clients.keys()]
        instruction = ReconnectIns(seconds=None)
        client_instructions = [(client_proxy, instruction) for client_proxy in clients]
        _ = reconnect_clients(
            client_instructions=client_instructions,
            max_workers=self.max_workers,
            timeout=timeout,
        )

    def _get_initial_parameters(
        self, server_round: int, timeout: Optional[float]
    ) -> Parameters:
        """[UNCHANGED] Get initial parameters from one of the available clients."""
        # Server-side parameter initialization
        parameters: Optional[Parameters] = self.strategy.initialize_parameters(
            client_manager=self._client_manager
        )
        if parameters is not None:
            log(INFO, "Using initial global parameters provided by strategy")
            return parameters

        # Get initial parameters from one of the clients
        log(INFO, "Requesting initial parameters from one random client")
        random_client = self._client_manager.sample(1)[0]
        ins = GetParametersIns(config={})
        get_parameters_res = random_client.get_parameters(
            ins=ins, timeout=timeout, group_id=server_round
        )
        if get_parameters_res.status.code == Code.OK:
            log(INFO, "Received initial parameters from one random client")
        else:
            log(
                WARN,
                "Failed to receive initial parameters from the client."
                " Empty initial parameters will be used.",
            )
        return get_parameters_res.parameters


def reconnect_clients(
    client_instructions: list[tuple[ClientProxy, ReconnectIns]],
    max_workers: Optional[int],
    timeout: Optional[float],
) -> ReconnectResultsAndFailures:
    """[UNCHANGED] Instruct clients to disconnect and never reconnect."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        submitted_fs = {
            executor.submit(reconnect_client, client_proxy, ins, timeout)
            for client_proxy, ins in client_instructions
        }
        finished_fs, _ = concurrent.futures.wait(
            fs=submitted_fs,
            timeout=None,  # Handled in the respective communication stack
        )

    # Gather results
    results: list[tuple[ClientProxy, DisconnectRes]] = []
    failures: list[Union[tuple[ClientProxy, DisconnectRes], BaseException]] = []
    for future in finished_fs:
        failure = future.exception()
        if failure is not None:
            failures.append(failure)
        else:
            result = future.result()
            results.append(result)
    return results, failures


def reconnect_client(
    client: ClientProxy,
    reconnect: ReconnectIns,
    timeout: Optional[float],
) -> tuple[ClientProxy, DisconnectRes]:
    """[UNCHANGED] Instruct client to disconnect and (optionally) reconnect later."""
    disconnect = client.reconnect(
        reconnect,
        timeout=timeout,
        group_id=None,
    )
    return client, disconnect


def fit_clients_async(
    server: AsyncServer,
    executor: SemiSynchronousScheduler,
    client_instructions: list[tuple[ClientProxy, FitIns]],
    max_workers: Optional[int],
    timeout: Optional[float],
    group_id: int,
):# -> FitResultsAndFailures:
    """ [MAJOR CHANGES - this now just adds a callback instead of gathering the results]
    
        Refine parameters concurrently on all selected clients."""
    submitted_fs = {
        executor.submit(float(ins.config["client_priority"]) if "client_priority" in ins.config else 1.0, fit_client,
                        lambda ftr: _handle_finished_future_after_fit(ftr, server=server, executor=executor),
                        client_proxy, ins, timeout, group_id)
        for client_proxy, ins in client_instructions
    }

    #for f in submitted_fs:
    #    f.add_done_callback(
    #    )shakespeare


def fit_client(
    client: ClientProxy, ins: FitIns, timeout: Optional[float], group_id: int, dev_name: str = ""
) -> tuple[ClientProxy, FitRes]:
    """[UNCHANGED] Refine parameters on a single client."""
    ins.config["dev_name"] = dev_name
    fit_res = client.fit(ins, timeout=timeout, group_id=group_id)
    return client, fit_res


def _handle_finished_future_after_fit(
    future: concurrent.futures.Future[Tuple[ClientProxy, FitRes]],  # type: ignore
    server: AsyncServer,
    executor: SemiSynchronousScheduler
    #results: list[tuple[ClientProxy, FitRes]],
    #failures: list[Union[tuple[ClientProxy, FitRes], BaseException]],
) -> None:
    """ [MAJOR CHANGES]
        
        Directly handle the aggregation of results from clients and restarting the client"""
    # Check if there was an exception
    failure = future.exception()
    if failure is not None:
        log(INFO, failure)
        if server.fail_with_client:
            server.in_training = False
            server.executor.shutdown(wait=True, cancel_futures=True)
            raise Exception("[FLOWER SERVER] Client failure")
        log(INFO, "Client failed :(")
        #failures.append(failure)
        return

    # print("Got a result :)")
    result: Tuple[ClientProxy, FitRes] = future.result()
    clientProxy, res = result


    if res.status.code == Code.OK:


        with server.param_lock:
            parameters_aggregated, _ = server.strategy.aggregate_fit(
                server.server_steps, [result], []
                )
            if parameters_aggregated is not None:
                server.update_params(parameters_aggregated)
            server_round = server.server_steps

        server.history.add_metrics_distributed_fit(
            server_round=server_round,
            metrics={"sample_sizes": res.num_examples, **res.metrics },
            client_id=clientProxy.cid
        )

        server.client_manager().add_round(clientProxy.cid)

        if server.in_training:
            if server.eval_steps > 0 and server.client_manager().num_rounds(clientProxy.cid) % server.eval_steps == 0:
                log(INFO, f"[{server_round}/{server.max_steps}] Evaluating the client {clientProxy.cid}!")
                
                new_ins = server.strategy.configure_client_evaluate(
                    server_round=server_round,
                    parameters=server.parameters,
                    client_id=clientProxy.cid,
                    client_manager=server.client_manager(),
                )
                if new_ins is None:
                    log(INFO, f"Client {clientProxy.cid} excluded from now on")
                else:
                    ftr = executor.submit(float(new_ins.config["client_priority"]) if "client_priority" in new_ins.config else 1.0,
                                          evaluate_client, lambda ftr: _handle_finished_future_after_evaluate(ftr, server, executor), client=clientProxy, ins=new_ins, timeout=None, group_id=server_round)
                    #ftr.add_done_callback(lambda ftr: _handle_finished_future_after_evaluate(ftr, server, executor))
            else:
                log(INFO, f"[{server_round}/{server.max_steps}] Starting the client {clientProxy.cid} again!")
                with server.param_lock:
                    new_ins = server.strategy.configure_client_fit(
                        server_round=server_round,
                        parameters=server.parameters,
                        client_id=clientProxy.cid,
                        client_manager=server.client_manager(),
                    )
                if new_ins is None:
                    log(INFO, f"Client {clientProxy.cid} excluded from now on")
                else:
                    ftr = executor.submit(float(new_ins.config["client_priority"]) if "client_priority" in new_ins.config else 1.0,
                                          fit_client, lambda ftr: _handle_finished_future_after_fit(ftr, server, executor), client=clientProxy, ins=new_ins, timeout=None, group_id=server_round)
                    #ftr.add_done_callback()
        else:
            # TODO - client should restart on a non-ok message 
            log(INFO, f"Client {clientProxy.cid} seen termination")
    else:
        # TODO - client should restart on a non-ok message 
        log(INFO, f"Client {clientProxy.cid} seen termination")


def evaluate_client(
    client: ClientProxy,
    ins: EvaluateIns,
    timeout: Optional[float],
    group_id: int,
) -> tuple[ClientProxy, EvaluateRes]:
    """[UNCHANGED - maybe deprecate as above] Evaluate parameters on a single client."""
    evaluate_res = client.evaluate(ins, timeout=timeout, group_id=group_id)
    return client, evaluate_res


def _handle_finished_future_after_evaluate(
    future: concurrent.futures.Future[Tuple[ClientProxy, EvaluateRes]],  # type: ignore
    server: AsyncServer,
    executor: SemiSynchronousScheduler
) -> None:
    """ [MAJOR CHANGES]
        
        Report evaluation result and restart client"""
    # Check if there was an exception
    failure = future.exception()
    if failure is not None:
        log(INFO, failure)
        log(INFO, "Client failed :(")
        #failures.append(failure)
        return

    # print("Got a result :)")
    result: Tuple[ClientProxy, EvaluateRes] = future.result()
    clientProxy, res = result

    if res.status.code == Code.OK:
        server.history.add_metrics_distributed(
            server_round=server.server_steps,
            metrics={"sample_sizes": res.num_examples, **res.metrics },
            client_id=clientProxy.cid
        )
        
        server.history.add_loss_distributed(
            server_round=server.server_steps,
            loss=res.loss,
            client_id=clientProxy.cid
        )
        log(INFO, f"Received evaluation {str(res.metrics)} from client {clientProxy.cid} ")

    #server._client_manager.add_round(clientProxy.cid)

    if server.in_training:
        log(INFO, f"Yippie! Starting the client {clientProxy.cid} again post evaluation!")
        new_ins = server.strategy.configure_client_fit(
            server_round=server.server_steps,
            parameters=server.parameters,
            client_id=clientProxy.cid,
            client_manager=server.client_manager(),
        )
        if new_ins is None:
            log(INFO, f"Client {clientProxy.cid} excluded from now on")
        else:
            ftr = executor.submit(float(new_ins.config["client_priority"]) if "client_priority" in new_ins.config else 1.0, fit_client, lambda ftr: _handle_finished_future_after_fit(ftr, server, executor), client=clientProxy, ins=new_ins, timeout=None, group_id=server.server_steps)
            #ftr.add_done_callback(lambda ftr: _handle_finished_future_after_fit(ftr, server, executor))
    else:
        log(INFO, f"Client {clientProxy.cid} seen termination")



#TODO
def init_async_defaults(
    strategy: Optional[AsyncStrategy],
    server: Optional[AsyncServer],
    config: Optional[ServerConfig],
    client_manager: Optional[AsyncClientManager],
) -> tuple[AsyncServer, ServerConfig]:
    """Create server instance if none was given."""
    if server is None:
        if client_manager is None:
            client_manager = SimpleAsyncClientManager()
        if strategy is None:
            raise ValueError("No strategy provided!")
            #strategy = FedAvg()
        else: server = AsyncServer(client_manager=client_manager, strategy=strategy)
    elif strategy is not None:
        log(WARN, "Both server and strategy were provided, ignoring strategy")

    # Set default config values
    if config is None:
        config = ServerConfig()

    return server, config


def run_async_fl(
    server: AsyncServer,
    config: ServerConfig,
) -> AsyncHistory:
    """ [UNCHANGED but map types by Async] 
    
        Train a model on the given server and return the History object."""
    hist, elapsed_time = server.fit(
        num_rounds=config.num_rounds, timeout=config.round_timeout
    )

    log(INFO, "")
    log(INFO, "[SUMMARY]")
    log(INFO, "Run finished %s round(s) in %.2fs", config.num_rounds, elapsed_time)
    for line in io.StringIO(str(hist)):
        log(INFO, "\t%s", line.strip("\n"))
    log(INFO, "")

    # Graceful shutdown
    server.disconnect_all_clients(timeout=config.round_timeout)

    return hist
