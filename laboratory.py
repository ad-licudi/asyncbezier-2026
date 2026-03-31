import ray
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.nn import Parameter
from torch.utils.data import DataLoader
import os
import pickle
from dataclasses import dataclass,field 
from typing import Optional, Any, Tuple, Iterator
from datetime import datetime
from tabulate import tabulate
import matplotlib.pyplot as plt
from tqdm import tqdm
from collections.abc import Callable
import heapq

from flwr.common import Context
from flwr.client import Client, ClientApp
from flwr.server import ServerApp, ServerConfig, ServerAppComponents
from flwr.simulation import run_simulation

from flwr_async.server.async_history import PickledHistory, AsyncHistory
from flwr_async.client.async_client import AsyncClient, set_parameters, Criterion
from flwr_async.checkpointing import Checkpoint
from flwr_async.server.async_client_manager import SimpleAsyncClientManager
from flwr_async.server.async_server import AsyncServer, MetricPatience
from flwr_async.client.fedmode_client import FedModeClient
from flwr_async.server.strategy.asgd import ASGD
from flwr_async.client.training import train,test

from leaf_loaders import load_leaf_dataset
import methods
import scenarios
from client_util import metric_agg
from visualisers import HistoryVisualiser, Evaluator
from methods import FedModeVariant

BatchType = dict[str, list[torch.Tensor]]
StandardDataLoader = DataLoader[BatchType]
OptimizerFactory = Callable[[Iterator[Parameter]], Optimizer]
CriterionFactory = Callable[[StandardDataLoader], Optimizer]
CriterionModifier = Callable[[Criterion, torch.Tensor, torch.Tensor], torch.Tensor]

backend_config = {"client_resources": {"num_gpus": 1, "num_cpus": 1}}
class Laboratory:
    def __init__(self):
        self.methods: dict[str, methods.MethodFactory] = {}
        self.scenarios: dict[str, scenarios.ScenarioFactory] = {}
        if not os.path.isdir("traces"): os.mkdir("traces")

    def purge_run(self, scenario_name: str, method_name: str, run_id: Optional[str], exclude_cps = False):
        try:
            os.remove(f"traces/{scenario_name}/{method_name}/{run_id}.pkl")
        except (OSError, FileNotFoundError): pass
        try:
            os.remove(f"traces/{scenario_name}/{method_name}/histories/{run_id}.pkl")
        except (OSError, FileNotFoundError): pass
        cps = self.list_checkpoints(scenario_name, method_name)[method_name]

        if exclude_cps: return
        for cp in cps:
            if not cp.startswith(run_id): continue
            try:
                os.remove(f"traces/{scenario_name}/{method_name}/histories/{run_id}.pkl")
            except (OSError, FileNotFoundError): pass
    
    def purge_short(self, scenario_name, method_name, thresh = 60):
        runs = self.list_runs(scenario_name, method_name)[method_name]
        for run_id in runs:
            try:
                hist = self.get_hist(scenario_name, method_name, run_id)
            except FileNotFoundError:
                print (f"[-] PURGING {run_id} (NO HIST)")
                self.purge_run(scenario_name, method_name, run_id)
                continue

            run_len = hist.metrics_centralized[list(hist.metrics_centralized.keys())[0]][-1][0]
            if run_len < thresh:
                print (f"[-] PURGING {run_id} ({run_len})")
                self.purge_run(scenario_name, method_name, run_id)

    def register_method(self, method: methods.MethodFactory):
        self.methods[method.name] = method
    
    def list_methods(self):
        return list(self.methods.keys())
    
    def register_scenario(self, scenario: scenarios.ScenarioFactory):
        self.scenarios[scenario.name] = scenario
        if not os.path.isdir(f"traces/{scenario.name}"):
            os.mkdir(f"traces/{scenario.name}")

    def list_scenarios(self):
        return list(self.scenarios.keys())
    
    def get_hypers_sc(self, key: str):
        return self.scenarios[key].defaults

    def get_hypers_me(self, key: str):
        return self.methods[key].defaults

    def list_runs(self, scenario_name: str = None, method_name: str = None):
        if scenario_name is not None:
            if not os.path.isdir(f"traces/{scenario_name}"):
                raise ValueError(f"Cannot find scenario '{scenario_name}'. Must be one of: {self.list_scenarios()}")
            runs = {}
            if method_name is not None:
                if not os.path.isdir(f"traces/{scenario_name}/{method_name}"):
                    raise ValueError(f"Cannot find method '{method_name}'. Must be one of: {os.listdir(f'traces/{scenario_name}')}")
                run_names = [ n[:-4] for n in os.listdir(f"traces/{scenario_name}/{method_name}") if n.endswith(".pkl") ]
                runs[method_name] = sorted(run_names)
            else:
                for method_name in os.listdir(f"traces/{scenario_name}"):
                    run_names = [ n[:-4] for n in os.listdir(f"traces/{scenario_name}/{method_name}") if n.endswith(".pkl") ]
                    runs[method_name] = sorted(run_names)
            return runs
        elif method_name is not None:
            runs = {}
            if scenario_name is not None:
                if not os.path.isdir(f"traces/{scenario_name}"):
                    raise ValueError(f"Cannot find scenario '{scenario_name}'. Must be one of: {self.list_scenarios()}")
                if method_name in os.listdir(f"traces/{scenario_name}"):
                    run_names = [ n[:-4] for n in os.listdir(f"traces/{scenario_name}/{method_name}") if n.endswith(".pkl") ]
                    runs[scenario_name] = sorted(run_names)
                else:
                    raise ValueError(f"Cannot find method '{method_name}'. Must be one of: {os.listdir(f'traces/{scenario_name}')}")
            else:
                for scenario_name in self.scenarios:
                    if method_name in os.listdir(f"traces/{scenario_name}"):
                        run_names = [ n[:-4] for n in os.listdir(f"traces/{scenario_name}/{method_name}") if n.endswith(".pkl") ]
                        runs[scenario_name] = sorted(run_names)
            return runs
        else:
            raise ValueError("At least one of scenario_name or method_name must not be None!")
        
    def get_run(self, scenario_name: str, method_name: str, run_id: Optional[str]):
        if not os.path.isdir(f"traces/{scenario_name}"):
            raise ValueError(f"Cannot find scenario '{scenario_name}'. Must be one of: {self.list_scenarios()}")
        if not os.path.isdir(f"traces/{scenario_name}/{method_name}"):
            raise ValueError(f"Cannot find method '{method_name}'. Must be one of: {os.listdir(f'traces/{scenario_name}')}")
        if not os.path.isfile(f"traces/{scenario_name}/{method_name}/{run_id}.pkl"):
            run_names = [ n[:-4] for n in os.listdir(f"traces/{scenario_name}/{method_name}") if n.endswith(".pkl") ]
            raise ValueError(f"Cannot find run '{run_id}'. Must be one of: {run_names}")
        
        with open(f"traces/{scenario_name}/{method_name}/{run_id}.pkl", "rb") as f:
            dat = pickle.load(f)
        
        return LaboratoryRun.from_pickled(self, dat)
    
    def get_hist(self, scenario_name: str, method_name: str, run_id: Optional[str]):
        if not os.path.isdir(f"traces/{scenario_name}"):
            raise ValueError(f"Cannot find scenario '{scenario_name}'. Must be one of: {self.list_scenarios()}")
        if not os.path.isdir(f"traces/{scenario_name}/{method_name}"):
            raise ValueError(f"Cannot find method '{method_name}'. Must be one of: {os.listdir(f'traces/{scenario_name}')}")
        if not os.path.isfile(f"traces/{scenario_name}/{method_name}/{run_id}.pkl"):
            run_names = [ n[:-4] for n in os.listdir(f"traces/{scenario_name}/{method_name}") if n.endswith(".pkl") ]
            raise ValueError(f"Cannot find run '{run_id}'. Must be one of: {run_names}")
        
        with open(f"traces/{scenario_name}/{method_name}/histories/{run_id}.pkl", "rb") as f:
            dat = pickle.load(f)
        
        return AsyncHistory(dat, scenario_name, method_name, run_id)
    
    def list_checkpoints(self, scenario_name: str, method_name: Optional[str] = None):
        if not os.path.isdir(f"traces/{scenario_name}"):
            raise ValueError(f"Cannot find scenario '{scenario_name}'. Must be one of: {self.list_scenarios()}")
        
        cps = {}
        if method_name is not None:
            if not os.path.isdir(f"traces/{scenario_name}/{method_name}"):
                raise ValueError(f"Cannot find method '{method_name}'. Must be one of: {os.listdir(f'traces/{scenario_name}')}")
            cp_names = [ n[:-4] for n in os.listdir(f"traces/{scenario_name}/{method_name}/checkpoints") if n.endswith(".pkl") ]
            cps[method_name] = cp_names
        else:
            for method_name in os.listdir(f"traces/{scenario_name}"):
                cp_names = [ n[:-4] for n in os.listdir(f"traces/{scenario_name}/{method_name}/checkpoints") if n.endswith(".pkl") ]
                cps[method_name] = cp_names
        
        return cps
    
    def get_cp(self, scenario_name: str, method_name: str, cp_id: Optional[str] = None):
        if not os.path.isdir(f"traces/{scenario_name}"):
            raise ValueError(f"Cannot find scenario '{scenario_name}'. Must be one of: {self.list_scenarios()}")
        if not os.path.isdir(f"traces/{scenario_name}/{method_name}"):
            raise ValueError(f"Cannot find method '{method_name}'. Must be one of: {os.listdir(f'traces/{scenario_name}')}")
        
        cp_names = [ n[:-4] for n in os.listdir(f"traces/{scenario_name}/{method_name}/checkpoints") if n.endswith(".pkl") ]
        if cp_id is None: cp_id = sorted(cp_names)[-1]
        if not os.path.isfile(f"traces/{scenario_name}/{method_name}/checkpoints/{cp_id}.pkl"):
            raise ValueError(f"Cannot find checkpoint '{cp_id}'. Must be one of: {cp_names}")
        
        with open(f"traces/{scenario_name}/{method_name}/checkpoints/{cp_id}.pkl", "rb") as f:
            dat = pickle.load(f)
        print ("RETURNING DAT LEN",len(dat))
        #print ("MODELS ARE:", Checkpoint(dat[0], dat[1], dat[2]).models)
        return Checkpoint(dat[0], dat[1], dat[2])

    def summarise_cps(self, scenario_name: str, method_name: str, cps: list[str], k: str = "acc", threshold: float = 75.0):
        run_ids = [ "_".join(cp.split("_")[:-1]) for cp in cps ]
        cp_ts = { id: int(cp.split("_")[-1]) for id,cp in zip(run_ids,cps) }
        hists = {}
        for id in run_ids:
            try:
                hists[id] = self.get_hist(scenario_name, method_name, id) 
            except FileNotFoundError: continue
        
        results = {}
        eta_gs = []
        for id in hists:
            hist: AsyncHistory = hists[id]

            run = self.get_run(scenario_name, method_name, id)
            eta_g = run.method_hypers["eta_g"]
            eta_gs.append(eta_g)
            seed = run.scenario_hypers["random_seed"] if "random_seed" in run.scenario_hypers else 1337
            local_epochs = run.method_hypers["epochs"]
            swa = f"{run.method_hypers['swa_threshold']} % {run.method_hypers['swa_period']}" if "swa_threshold" in run.method_hypers and "swa_period" in run.method_hypers else "None"
            idx_adj = sum([n for _,_,n in run.lineage]) if run.lineage is not None else 0
            
            record = hist.metrics_centralized[k]
            if hasattr(record[0][1], "__len__"):
                idxs = [r for r,_ in record]
                record_matrix = np.array([r for _,r in record])
                means,stdevs = np.mean(record_matrix, axis = 1), np.std(record_matrix[:,1:], axis = 1)
                
                best_idx = np.argmax(means)#np.argmin(np.abs(np.array(idxs) - cp_ts[id]))#
                #print (cp_ts[id],idxs)
                threshold_idx = np.argmax(means > threshold)
                best_metric = [means[best_idx], record[threshold_idx][0], idxs[best_idx]]
            else:
                idxs = [r for r,_ in record]
                record_matrix = np.array([r for _,r in record])
                best_idx = np.argmax(record_matrix)#np.argmin(np.abs(np.array(idxs) - cp_ts[id]))
                threshold_idx = np.argmax(record_matrix > threshold)
                best_metric = [record_matrix[best_idx], record[threshold_idx][0], idxs[best_idx]]
            results[id] = best_metric
        
        bs, ts = [ results[id][0] for id in results ], [ results[id][1] for id in results ]
        print ("Eta gs", eta_gs)
        print ("Bests:", bs)
        print ("idxs:",  [ results[id][2] for id in results ])
        print ("Threshold ts:", ts)

        print ("BEST:", f"${np.mean(bs).round(2)} \\pm {np.std(bs).round(2)}$")
        print ("THRESH:", f"${int(np.mean(ts).round(0))} \\pm {np.std(ts).round(1)}$")
        
    def summarise_method(self, scenario_name: str, method_name: str, threshold: float = 75.0):
        run_ids = self.list_runs(scenario_name, method_name)[method_name]
        hists = {}
        for id in run_ids:
            try:
                hists[id] = self.get_hist(scenario_name, method_name, id) 
            except FileNotFoundError: continue
            
        
        results = {}
        for id in hists:
            hist: AsyncHistory = hists[id]

            best_metrics = {}
            run = self.get_run(scenario_name, method_name, id)
            eta_g = run.method_hypers["eta_g"]
            seed = run.scenario_hypers["random_seed"] if "random_seed" in run.scenario_hypers else 1337
            local_epochs = run.method_hypers["epochs"]
            swa = f"{run.method_hypers['swa_threshold']} % {run.method_hypers['swa_period']}" if "swa_threshold" in run.method_hypers and "swa_period" in run.method_hypers else "None"
            idx_adj = sum([n for _,_,n in run.lineage]) if run.lineage is not None else 0
            for k in hist.metrics_centralized:
                record = hist.metrics_centralized[k]
                if hasattr(record[0][1], "__len__"):
                    record_matrix = np.array([r for _,r in record])
                    means,stdevs = np.mean(record_matrix, axis = 1), np.std(record_matrix[:,1:], axis = 1)
                    best_idx = np.argmax(means)
                    threshold_idx = np.argmax(means > threshold)
                    best_metrics[k] = [f"{record[best_idx][0]} (+{idx_adj})", means[best_idx], stdevs[best_idx], record[threshold_idx][0], eta_g, local_epochs, seed]
                else:
                    record_matrix = np.array([r for _,r in record])
                    best_idx = np.argmax(record_matrix)
                    threshold_idx = np.argmax(record_matrix > threshold)
                    best_metrics[k] = [f"{record[best_idx][0]} (+{idx_adj})", record_matrix[best_idx], record[threshold_idx][0], eta_g, local_epochs, seed]
            results[id] = best_metrics
        all_metrics = set()
        for id in results: all_metrics = all_metrics.union(results[id].keys())

        for metric_name in all_metrics:
            print (f"\n=== {metric_name} ===\n")
            table = [
                [id] + results[id][metric_name] for id in results if metric_name in results[id]
            ]

            headers = ["Run ID", "Best t", "Best Mean", "Stdev", "Threshold t", "eta", "Local Epochs", "Seed"] if len(table[0]) > 7 else ["Run ID", "Best t", "Best", "Threshold t", "eta", "Local Epochs", "Seed"]
            print(tabulate(table, headers=headers))

    def evaluate_params(self, scenario_name: str, method_name: str, run_id, params, device = torch.device("cpu"), extra_metrics = {}, skip_val = False):
        run = self.get_run(scenario_name, method_name, run_id)
        scenario_hypers = run.scenario_hypers
        scenario,scenario_hypers = self.scenarios[scenario_name](scenario_hypers)
        net = scenario.architecture(device)
        set_parameters(net, params)

        random_seed = 1337
        #if "random_seed" in scenario_hypers: random_seed = scenario_hypers["random_seed"]
        pd = load_leaf_dataset(scenario.dataset, random_seed=random_seed)
        print ("[-] Evaluating central test...")
        _, _, testloader = scenario.leaf_loader(pd, 0) 
        tms = scenario.test_metrics
        for k in extra_metrics:
            if k not in tms: tms[k] = extra_metrics[k]
        test_loss, test_metrics = test(net, testloader, scenario.criterion, device, tms)
        stdevs = {}
        for key in test_metrics:
            if type(test_metrics[key]) == bytes:
                test_metrics[key] = np.frombuffer(test_metrics[key])
                stdevs[key] = np.std(test_metrics[key][1:])
    

        print (f"[+] TEST LOSS: {test_loss}, TEST METRICS: {test_metrics}\n")
        print (f"[+] METRIC STDEVS: {stdevs}\n")

        if skip_val:
            return test_loss, test_metrics, None, None

        print ("[-] Evaluating client val...")
        val_losses = []
        val_mets = []
        for i in tqdm(range(run.scenario_hypers["num_clients"])):
            set_parameters(net, params)
            _, valloader, _ = scenario.leaf_loader(pd, i)
            val_loss, val_met = test(net, valloader, scenario.criterion, device, tms)
            for met in val_met:
                if type(val_met[met]) == bytes: 
                    val_met[met] = np.frombuffer(val_met[met])
            val_losses.append(val_loss); val_mets.append(val_met)
        print (f"[+] AVERAGE VAL LOSS: {np.mean(val_losses)}")
        for met in val_mets[0]:
            print (f"[+] AVERAGE VAL {met}: {np.mean([vm[met] for vm in val_mets])}")

                
        def compute_gini(X):
            X = np.array(X)
            if len(X.shape) == 1: X = X.reshape(-1, 1)

            N, mu = X.shape[0], np.mean(X, axis = 0)
            
            assert N > 0 and np.all(np.abs(mu) > 1e-6), "X must be nonempty and have nonzero mean!"

            numer = np.sum([np.sum(np.abs(X - X[i]), axis = 0) for i in range(N)], axis = 0)
            denom = 2 * N * N * np.mean(X, axis = 0)
            res = numer / denom
            return res[0] if X.shape[1] <= 0 else res

        def compute_theil(X):
            X = np.array(X)
            if len(X.shape) == 1: X = X.reshape(-1, 1)
            N, mu = X.shape[0], np.mean(X, axis = 0)
            assert N > 0 and np.all(np.abs(mu) > 1e-6), "X must be nonempty and have nonzero mean!"
            
            res = np.sum(X * np.log( X / mu ), axis = 0) / (mu * N)
            return res[0] if X.shape[1] <= 0 else res
        
        print (f"[+] VAL LOSS GINI: {compute_gini(val_losses)}")
        for met in val_mets[0]:
            print (f"[+] VAL {met} GINI: {compute_gini([vm[met] for vm in val_mets])}")
        print (f"[+] VAL LOSS THEIL: {compute_theil(val_losses)}")
        for met in val_mets[0]:
            print (f"[+] VAL {met} THEIL: {compute_theil([vm[met] for vm in val_mets])}")

        return test_loss, test_metrics, val_losses, val_mets
    
    def test_swa(self, scenario_name: str, method_name: str, run_id: str, device = torch.device("cpu"), extra_metrics = {}, skip_val = False, period = 30, threshold = 150):
        cps = sorted([int(cpn.split("_")[-1]) for cpn in self.list_checkpoints(scenario_name)[method_name] if cpn.startswith(run_id)])
        if len(cps) == 0: 
            print (f"FAILED! NO CPS FOUND FOR {method_name}/{run_id}")
            return
        last = None
        models = []
        for cpi in tqdm(cps):
            if cpi < threshold: continue
            if last is not None and cpi < last + period: continue
            last = cpi
            cp = self.get_cp(scenario_name, method_name, f"{run_id}_{cpi}")
            models.append(cp.models["global"])
        if len(models) == 0: 
            print (f"FAILED! LATEST CP AT: {cps[-1]}")
            return
        
        params = [ np.array([m[i] for m in models]).mean(axis = 0) for i in range(len(models[0])) ]

        return self.evaluate_params(scenario_name, method_name, run_id, params, device, extra_metrics, skip_val)


    def evaluate_checkpoint(self, scenario_name: str, method_name: str, cp_id: Optional[str] = None, device = torch.device("cpu"), extra_metrics = {}, skip_val = False):
        cp = self.get_cp(scenario_name, method_name, cp_id)
        run_id = '_'.join(cp_id.split('_')[:-1])

        return self.evaluate_params(scenario_name, method_name, run_id, cp.models["global"], device, extra_metrics, skip_val)

    def list_recent_runs(self, N = 10):
        
        run_db = []
        oldest_ts = None
        for method_name in self.methods:
            for scenario_name in self.scenarios:
                try:
                    run_ids = self.list_runs(scenario_name, method_name)[method_name]
                except ValueError: continue

                hists = {}
                for id in run_ids:
                    if oldest_ts is not None and oldest_ts > id: continue
                    try:
                        hists[id] = self.get_hist(scenario_name, method_name, id) 
                    except FileNotFoundError: continue
                    
                
                for id in hists:
                    hist: AsyncHistory = hists[id]

                    run = self.get_run(scenario_name, method_name, id)
                    eta_g = run.method_hypers["eta_g"]
                    local_epochs = run.method_hypers["epochs"]
                    idx_adj = sum([n for _,_,n in run.lineage]) if run.lineage is not None else 0
                    
                    for k in hist.metrics_centralized:
                        if k not in ["acc", "auc"]: continue
                        record = hist.metrics_centralized[k]
                        final_t = record[-1][0]
                        if hasattr(record[0][1], "__len__"):
                            record_matrix = np.array([r for _,r in record])
                            means,stdevs = np.mean(record_matrix, axis = 1), np.std(record_matrix[:,1:], axis = 1)
                            best_idx = np.argmax(means)
                            best = means[best_idx]
                        else:
                            record_matrix = np.array([r for _,r in record])
                            best_idx = np.argmax(record_matrix)
                            best = record_matrix[best_idx]
                    entry = [id, scenario_name, method_name, f"{final_t} (+{idx_adj})", local_epochs, eta_g, best]
                    heapq.heappush(run_db, entry)
                    if len(run_db) > N:
                        heapq.heappop(run_db)
                        oldest_ts = run_db[0][0]
        run_tab = []
        while len(run_db) > 0: run_tab.append(heapq.heappop(run_db))
        headers = ["Run ID", "Scenario", "Method", "T", "Local Epochs", "eta", "Best"]
        print(tabulate(run_tab, headers=headers))


    def start_run(
        self,
        scenario_name: str,
        method_name: str,
        num_rounds:int        = 200,
        scenario_hypers: Optional[dict[str, Any]] = {},
        method_hypers: Optional[dict[str, Any]] = {},
        starting_point: Optional[str] = None,
        devices: list[str] = [],
        random_seed: int = 1337
    ) -> list[PickledHistory]:
        TEST_DEVICE = torch.device("cuda")
        run_id = datetime.today().strftime('%Y_%m_%d_%H_%M_%S')

        if not os.path.isdir(f"traces/{scenario_name}"):
            os.mkdir(f"traces/{scenario_name}")
        if not os.path.isdir(f"traces/{scenario_name}/{method_name}"):
            os.mkdir(f"traces/{scenario_name}/{method_name}")
            os.mkdir(f"traces/{scenario_name}/{method_name}/checkpoints")
            os.mkdir(f"traces/{scenario_name}/{method_name}/histories")

        scenario_hypers["random_seed"] = random_seed
        scenario, scenario_hypers = self.scenarios[scenario_name](scenario_hypers)
        NUM_PARTITIONS = scenario.num_partitions
        method, method_hypers = self.methods[method_name](method_hypers)

        print ("HYPERS", scenario_hypers, method_hypers)

        run = LaboratoryRun(
            self, scenario_name, method_name, run_id, scenario_hypers, method_hypers
        )    

        if starting_point is not None:
            prev_run_id, step = "_".join(starting_point[1].split("_")[:-1]), int(starting_point[1].split("_")[-1])
            previous_run = self.get_run(scenario_name, starting_point[0], prev_run_id)
            run.lineage = []
            if previous_run.lineage is not None:
                run.lineage += previous_run.lineage
            run.lineage.append((starting_point[0], prev_run_id, step))
            run.checkpoints = []
        run.save()

        pd = load_leaf_dataset(scenario.dataset, random_seed=random_seed)
        scenario.leaf_loader(pd, 0)

        ref = ray.put(pd)
        def client_fn(context: Context) -> Client:
            partition_id = int(context.node_config["partition-id"])
            pd_ = ray.get(ref)
            trainloader, valloader, _ = scenario.leaf_loader(pd_, partition_id) 

            net = scenario.architecture(TEST_DEVICE)
            net_global =  scenario.architecture(TEST_DEVICE)

            if isinstance(method, FedModeVariant):
                net_global =  scenario.architecture(TEST_DEVICE)
                return FedModeClient(
                    dataset          = scenario.dataset,
                    num_partitions   = scenario.num_partitions,
                    partition_id     = partition_id,
                    net              = net,
                    net_global       = net_global,
                    trainloader      = trainloader,
                    run_id           = run_id,
                    het_config       = None,
                    optimizer        = method.optimizer,
                    device           = TEST_DEVICE,
                    criterion        = method.criterion_override if method.criterion_override is not None else scenario.criterion,
                    valloader        = valloader,
                    return_gradients = False,
                    train_metrics    = scenario.train_metrics,#{"acc":compute_acc},#{"auc": compute_auc},
                    test_metrics     = scenario.test_metrics,#{"acc":compute_acc},#{"auc": compute_auc, "auprc": compute_auprc},
                    sampled_points   = method.sampled_points,
                    freeform         = method.freeform,
                    maxpool          = method.maxpool,
                    useval           = method.useval,
                    online           = method.online,
                    vertex_weighting = method.vertex_weighting,
                    agg_points       = method.agg_points,
                    interleaving     = method.interleaving,
                    decouple         = method.decouple,
                    bezier_agg       = method.bezier_agg,
                    linear           = method.linear,
                    bezier_optimizer = method.bez_optimizer,
                    bez_epochs       = method.bez_epochs,
                    starting_point   = starting_point,
                    cp_mgr = run
                )
            else:
                return AsyncClient(
                    dataset          = scenario.dataset,
                    num_partitions   = scenario.num_partitions,
                    partition_id     = partition_id,
                    run_id           = run_id,
                    net              = net,
                    trainloader      = trainloader,
                    het_config       = None,
                    optimizer        = method.optimizer,
                    device           = TEST_DEVICE,
                    criterion        = method.criterion_override if method.criterion_override is not None else scenario.criterion,
                    valloader        = valloader,
                    return_gradients = False,
                    train_metrics    = scenario.train_metrics,#{"acc":compute_acc},#{"auc": compute_auc},
                    test_metrics     = scenario.test_metrics,#{"auc": compute_auc, "auprc":compute_auprc}
                    starting_point   = starting_point,
                    cp_mgr=run
                )
        

        client = ClientApp(client_fn = client_fn)


        _, valloader, testloader = scenario.leaf_loader(pd, 0) 
            
        net = scenario.architecture(TEST_DEVICE)

        def test_fn(network: nn.Module, data_loader: StandardDataLoader):
            return test(
                network,
                data_loader,
                method.criterion_override if method.criterion_override is not None else scenario.criterion,
                TEST_DEVICE,
                scenario.test_metrics#{"auc": compute_auc, "auprc": compute_auprc}
            )

        test_m_names = list(sorted(scenario.test_metrics.keys()))
        train_m_names = list(sorted(scenario.train_metrics.keys()))
        save_metric = test_m_names[0] if len(test_m_names) > 0 else None
        evaluator = Evaluator(
            testloader = testloader, #valloader
            net = net,
            test_fn = test_fn,
            save_metric = save_metric,
            maximize_save_metric = True,
            baseline_name=f"hom_{scenario.name}_{method.name}"
        )

        strategy = ASGD(
            preprocessing_method  = method.preprocessing_method,
            adjustment_method     = method.adjustment_method,
            weighting_method      = method.weighting_method,
            config_method         = method.config_method,
            staleness_method      = method.staleness_method,
            update_history_length = method.update_history_len,
            evaluate_fn                     = evaluator.central_evaluate_fn,
            fit_metrics_aggregation_fn      = metric_agg,
            evaluate_metrics_aggregation_fn = metric_agg,
            cp_mgr=run,
            pd = pd,
            dc_trust_grad=method.dc_trust_grad,
            dc_ortho_correct=method.dc_ortho_correct,
            dc_ortho_threshold=method.dc_ortho_threshold,
            buffer_length=method_hypers["buffer_length"] if "buffer_length" in method_hypers else 1,
            beta_1=method_hypers["beta_1"] if "beta_1" in method_hypers else 0,
            beta_2=method_hypers["beta_2"] if "beta_2" in method_hypers else 0,
            delay_hinge=method_hypers["delay_hinge"] if "delay_hinge" in method_hypers else None,
            swa_threshold = method_hypers["swa_threshold"] if "swa_threshold" in method_hypers else None,
            swa_period = method_hypers["swa_period"] if "swa_period" in method_hypers else NUM_PARTITIONS,
            bps = scenario_hypers["bps"] if "bps" in scenario_hypers else 1,
            rotate = method_hypers["rotate"] if "rotate" in scenario_hypers else False
        )

        def server_fn(context: Context):
            config = ServerConfig(num_rounds=num_rounds)
            client_manager = SimpleAsyncClientManager()
            server = AsyncServer(
                    fail_with_client = True,
                    strategy=strategy,
                    client_manager = client_manager,
                    patience_handler = MetricPatience("auc", True, method.patience),
                    devices=devices,
                    run_id = run_id,
                    scenario_name=scenario_name,
                    method_name=method_name
                ) 
            # TODO TODO TODO make an asyncserverapp
            return ServerAppComponents(
                server=server, #type:ignore
                client_manager=client_manager,
                config=config,
                strategy=strategy
            )

        # Create the ServerApp
        fig = plt.figure()
        ax = fig.add_subplot(1, 1, 1) 
        server = ServerApp(server_fn=server_fn)
        visualiser = HistoryVisualiser(
            server=server,
            ax=ax,
            fig=fig,
            max_rounds=num_rounds * NUM_PARTITIONS,
            watchlist_central = [(n, None) for n in test_m_names],
            watchlist_distributed_train= [(n, "black") for n in train_m_names],
            #fit_sigmoid = True,
            title = f"Training curves for {method.name} on {scenario.name}"
        )

        evaluator.set_visualiser(visualiser)

        run_simulation(
            server_app=server,
            client_app=client,
            num_supernodes=NUM_PARTITIONS,
            backend_config=backend_config, #type:ignore
        )

        # HACK
        hist: AsyncHistory = server._server.history #type:ignore
        return hist.to_pickleable()
    
    def delete_run(self, run_name):
        raise NotImplementedError()
    
    def list_runs_with_info(self, n = 10):
        raise NotImplementedError()

    

    
def dict_factory():
    return {} 
@dataclass
class LaboratoryRun:
    lab: Laboratory
    scenario_name: str
    method_name: str
    run_id: str
    scenario_hypers: dict[str, Any] = field(default_factory=dict_factory)
    method_hypers: dict[str, Any] = field(default_factory=dict_factory)
    lineage: Optional[list[Tuple[str, int]]] = None
    checkpoints: Optional[list[Tuple[str, int]]] = None

    @classmethod
    def from_pickled(cls, lab: Laboratory, pickled: dict[str, Any]):
        return cls(
            lab, pickled["scenario"], pickled["method"], pickled["run_id"], pickled["s_hy"], pickled["m_hy"], pickled["lineage"], pickled["checkpoints"]
        )
    
    def save(self):
        pickles = {
            "scenario": self.scenario_name,
            "method": self.method_name,
            "run_id": self.run_id,
            "s_hy": self.scenario_hypers,
            "m_hy": self.method_hypers,
            "lineage": self.lineage,
            "checkpoints": self.checkpoints
        }
        #print ("INITIAL PICKLE AT:",f"traces/{self.scenario_name}/{self.method_name}/{self.run_id}_.pkl")
        with open(f"traces/{self.scenario_name}/{self.method_name}/{self.run_id}_.pkl", "wb+") as f:
            pickle.dump(pickles, f)
        os.replace(f"traces/{self.scenario_name}/{self.method_name}/{self.run_id}_.pkl",f"traces/{self.scenario_name}/{self.method_name}/{self.run_id}.pkl")
        #print ("MOVED TO:",f"traces/{self.scenario_name}/{self.method_name}/{self.run_id}_.pkl",f"traces/{self.scenario_name}/{self.method_name}/{self.run_id}.pkl")

    def load_starting_point(self, method_name: str, cp_id: Optional[str] = None):
        cp = self.lab.get_cp(self.scenario_name, method_name, cp_id)
        run_id, step = "_".join(cp_id.split("_")[:-1]), int(cp_id.split("_")[-1])
        previous_run = self.lab.get_run(self.scenario_name, method_name, run_id)
        if self.lineage is None:
            self.lineage = []
            if previous_run.lineage is not None:
                self.lineage += previous_run.lineage
            self.lineage.append((method_name, run_id, step))
        self.checkpoints = []
        self.save()
        return cp.models["global"]

    def save_checkpoint(self, step: int, cp: Checkpoint):
        with open(f"traces/{self.scenario_name}/{self.method_name}/checkpoints/{self.run_id}_{step}.pkl", "wb+") as f:
            pickle.dump(cp.to_pickleable(), f)
        if self.checkpoints is None: self.checkpoints = []
        self.checkpoints.append((f"{self.run_id}_{step}", step))
        self.save()

    def get_hist(self):
        return self.lab.get_hist(self.scenario_name, self.method_name, self.run_id)

    def visualise(self, fig, ax):
        hist = self.get_hist()
        scenario,_ = self.lab.scenarios[self.scenario_name](self.scenario_hypers)
        
        test_m_names = list(sorted(scenario.test_metrics.keys()))
        train_m_names = list(sorted(scenario.train_metrics.keys()))
        visualiser = HistoryVisualiser(
            server=hist,
            ax=ax,
            fig=fig,
            max_rounds=10 * hist.metrics_centralized[list(hist.metrics_centralized.keys())[0]][-1][0],
            watchlist_central = [(n, None) for n in test_m_names],
            watchlist_distributed_train= [(n, "black") for n in train_m_names],
            #fit_sigmoid = True,
            title = f"Training curves for {self.method_name} on {self.scenario_name}"
        )
        visualiser.visualise()
        #plt.show()

    

    
