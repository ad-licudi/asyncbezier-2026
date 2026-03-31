from laboratory import Laboratory
from methods import FedGS,GSAsyncBezierED,OrthoAsyncBezierED,AsyncFedED,FedOrtho,FedAsync,FedBuff,OrthoAsyncBezier,GSAsyncBezier,DC_ASGD
from scenarios import XRayScenario, ShakespeareScenario, FEMNISTScenario
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
lab = Laboratory()
lab.register_method(FedOrtho)
lab.register_method(FedAsync)
lab.register_method(OrthoAsyncBezier)
lab.register_method(OrthoAsyncBezierED)
lab.register_method(GSAsyncBezier)
lab.register_method(DC_ASGD)
lab.register_method(FedBuff)
lab.register_method(AsyncFedED)
lab.register_method(FedGS)
lab.register_method(GSAsyncBezierED)


lab.register_scenario(XRayScenario)
lab.register_scenario(ShakespeareScenario)
lab.register_scenario(FEMNISTScenario)


#N_BATCHES = 26_743
N_BATCHES = 4596# 709 # 748

def start_run(scenario, method, eta, epochs = 2, random_seed = 1337, sp = None, num_rounds = 12, rotate = False, bez_epochs = None):
    if bez_epochs is None: bez_epochs = min(epochs, 2)
    split_attr = "identity" if scenario == "XRay" else ("y" if scenario == "FEMNIST" else "play")
    alpha = 0 if scenario in ("Shakespeare", "XRay") else 0.5
    N = 4596 if scenario == "FEMNIST" else (26_743 if scenario == "Shakespeare" else 709)
    lab.start_run(
        scenario,
        method,
        num_rounds = num_rounds,
        devices = ["cuda", "cuda"],
        scenario_hypers = {"num_clients": 30, "split_attr": split_attr, "dirichlet_alpha": alpha },
        method_hypers={ "total_batches": N, "eta_g": eta, "epochs": epochs, "bez_epochs": bez_epochs, "rotate": rotate },
        random_seed=random_seed,
        starting_point=sp
    )

def run_fm_suite(epochs, skips = [], random_seed = 1337):
    lrs = {
        "FedAsync": 3.0,
        "FedOrtho": 3.0,
        "FedGS": 1.0,
        "DC-ASGD": 1.0,
        "FedBuff": 1.0,
        "AsyncFedED": 0.25,
        "GSAsyncBezier": 0.5,
        "GSAsyncBezierED": 0.25
    }
    for name in lrs:
        if name in skips: continue
        start_run("FEMNIST", name, lrs[name], epochs = epochs, random_seed = random_seed)


def run_xr_suite(epochs, skips = [], random_seed = 1337, bez_epochs = 2):
    lrs = {
        "FedAsync": 2.0,
        "FedOrtho": 2.0,
        "FedGS": 1.0,
        "DC-ASGD": 1.0,
        "FedBuff": 1.0,
        "AsyncFedED": 0.5,
        "GSAsyncBezier": 0.5,
        "GSAsyncBezierED": 0.25
    }
    for name in lrs:
        if name in skips: continue
        if hasattr(lrs[name], "__len__"):
            for lr in lrs[name]: start_run("XRay", name, lr, epochs = epochs, random_seed = random_seed, bez_epochs=bez_epochs)
        else: start_run("XRay", name, lrs[name], epochs = epochs, random_seed = random_seed, bez_epochs=bez_epochs)

def run_sh_suite(epochs, skips = [], random_seed = 1337):
    lrs = {
        "FedAsync": 5.0,
        "FedOrtho": 5.0,
        "FedGS": 2.5,
        "DC-ASGD": 2.5,
        "FedBuff": 2.0,
        "AsyncFedED": 1.5,
        "GSAsyncBezier": 1.5,
        "GSAsyncBezierED": 1.0
    }
    for name in lrs:
        if name in skips: continue
        start_run("Shakespeare", name, lrs[name], epochs = epochs, random_seed = random_seed)


run_fm_suite(2)
run_xr_suite(2)
run_sh_suite(2)