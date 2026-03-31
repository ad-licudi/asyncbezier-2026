from typing import Optional, Iterator
import torch
import torch.nn as nn
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from collections.abc import Callable
from torch.optim import Optimizer
from torch.nn import Parameter
from datetime import datetime
import flwr
from flwr.client import Client, ClientApp
from flwr.common import Context
from flwr.server import ServerApp, ServerConfig, ServerAppComponents
from flwr.simulation import run_simulation

from flwr_async.client.async_client import HetConfig, AsyncClient, Criterion
from flwr_async.server.async_server import AsyncServer, MetricPatience
from flwr_async.server.async_history import PickledHistory
from flwr_async.client.fedmode_client import FedModeClient
from flwr_async.server.strategy.asgd import ASGD
from flwr_async.client.training import train,test
from flwr_async.server.async_client_manager import SimpleAsyncClientManager
from leaf_loaders import load_leaf_dataset
from client_util import metric_agg
from visualisers import HistoryVisualiser, Evaluator
from scenarios import Scenario
from methods import Method, FedModeVariant
from laboratory import LaboratoryRun


DEVICE = torch.device("cuda")  
print(f"Training on {DEVICE}")
print(f"Flower {flwr.__version__} / PyTorch {torch.__version__}")

backend_config = {"client_resources": {"num_gpus": 1, "num_cpus": 1}}
if DEVICE.type == "cuda":
    backend_config = {"client_resources": {"num_gpus": 1, "num_cpus": 1}}

OptimizerFactory = Callable[[Iterator[Parameter]], Optimizer]
CriterionModifier = Callable[[Criterion, torch.Tensor, torch.Tensor], torch.Tensor]


def run_baseline(
    scenario: Scenario,
    het_config: HetConfig,
    ax:Axes,
    fig:Figure,
    method: Method,
    folds:int = 1,
    num_rounds:int        = 200,
    starting_point: Optional[str] = None,
    devices: list[str] = []
) -> list[PickledHistory]:
    NUM_PARTITIONS = scenario.num_partitions
    partitioner = scenario.partitioner
    histories: list[PickledHistory] = []
    cp_mgr = LaboratoryRun()
    if starting_point is not None:
        toks = starting_point.split("_")
        slash_toks = starting_point.split("/")
        step = None if len(slash_toks) != 2 else int(slash_toks[1])
        if len(toks) == 1:
            ndarrays = cp_mgr.load_starting_point(dataset=scenario.dataset, strategy=toks[0], step=step)
        else:
            ndarrays = cp_mgr.load_starting_point(dataset=scenario.dataset, run_id=slash_toks[0], step=step)
        #ndarrays = cp.new_global
    for _ in range(folds):
        run_id = method.name + datetime.today().strftime('%Y_%m_%d_%H_%M_%S')
        pd = load_leaf_dataset(scenario.dataset)
            
        def client_fn(context: Context) -> Client:
            partition_id = int(context.node_config["partition-id"])
            trainloader, valloader, _ = scenario.leaf_loader(pd, partition_id) 
            net = scenario.architecture(DEVICE).to(DEVICE)
            print ("CP MGR HAS THE FOLLOWING SERVERS LISTENING", cp_mgr.servers)
            #cp_mgr.register_server(f"Client{partition_id}")
            if isinstance(method, FedModeVariant):
                net_global =  scenario.architecture(DEVICE).to(DEVICE)
                return FedModeClient(
                    dataset          = scenario.dataset,
                    num_partitions   = scenario.num_partitions,
                    partition_id     = partition_id,
                    net              = net,
                    net_global       = net_global,
                    trainloader      = trainloader,
                    run_id           = run_id,
                    het_config       = het_config,
                    optimizer        = method.optimizer,
                    device           = DEVICE,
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
                    cp_mgr = cp_mgr
                )
            else:
                return AsyncClient(
                    dataset          = scenario.dataset,
                    num_partitions   = scenario.num_partitions,
                    partition_id     = partition_id,
                    run_id           = run_id,
                    net              = net,
                    trainloader      = trainloader,
                    het_config       = het_config,
                    optimizer        = method.optimizer,
                    device           = DEVICE,
                    criterion        = method.criterion_override if method.criterion_override is not None else scenario.criterion,
                    valloader        = valloader,
                    return_gradients = False,
                    train_metrics    = scenario.train_metrics,#{"acc":compute_acc},#{"auc": compute_auc},
                    test_metrics     = scenario.test_metrics,#{"auc": compute_auc, "auprc":compute_auprc}
                    starting_point   = starting_point,
                    cp_mgr=cp_mgr
                )

        client = ClientApp(client_fn = client_fn)

        _, _, testloader = scenario.leaf_loader(pd, 0) 
            
        net = scenario.architecture(DEVICE).to(DEVICE)

        def test_fn(network: nn.Module, data_loader):
            return test(
                network,
                data_loader,
                method.criterion_override if method.criterion_override is not None else scenario.criterion,
                DEVICE,
                scenario.test_metrics#{"auc": compute_auc, "auprc": compute_auprc}
            )

        test_m_names = list(sorted(scenario.test_metrics.keys()))
        train_m_names = list(sorted(scenario.train_metrics.keys()))
        save_metric = test_m_names[0] if len(test_m_names) > 0 else None
        evaluator = Evaluator(
            testloader = testloader,
            net = net,
            test_fn = test_fn,
            save_metric = save_metric,
            maximize_save_metric = True,
            baseline_name=f"hom_{scenario.name}_{method.name}"
        )

        match partitioner.__class__.__name__:
            case "IidPartitioner": partitioner_type = "iid"
            case "LinearPartitioner": partitioner_type = "linear"
            case "EICUPartitioner": partitioner_type = "eicu"
            case _: partitioner_type = "linear"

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
            partitioner_type=partitioner_type,
            cp_mgr=cp_mgr,
            pd = pd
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
                    run_id = run_id
                ) 
            # TODO TODO TODO make an asyncserverapp
            return ServerAppComponents(
                server=server, #type:ignore
                client_manager=client_manager,
                config=config,
                strategy=strategy
            )

        # Create the ServerApp
        server = ServerApp(server_fn=server_fn)
        visualiser = HistoryVisualiser(
            server=server,
            ax=ax,
            fig=fig,
            max_rounds=num_rounds * NUM_PARTITIONS,
            watchlist_central = [(n, None) for n in test_m_names],
            watchlist_distributed_train= [(n, "black") for n in train_m_names],
            #fit_sigmoid = True,
            title = f"Training curves for {folds}-fold {method.name} on {scenario.name}"
        )

        evaluator.set_visualiser(visualiser)

        run_simulation(
            server_app=server,
            client_app=client,
            num_supernodes=NUM_PARTITIONS,
            backend_config=backend_config, #type:ignore
        )

    return histories
