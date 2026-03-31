from flwr.common import NDArrays, Scalar, NDArray
from flwr.server import ServerApp
from torch import nn
from flwr_async.client.async_client import set_parameters
from collections.abc import Callable
from typing import Tuple, Optional, Any
from pickle import dump
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from flwr_async.server.async_server import AsyncServer
from flwr_async.server.async_history import AsyncHistory
import numpy as np
from IPython.display import display, clear_output #type:ignore
from scipy.optimize import minimize # type:ignore

def fit_sigmoid(observation_array: NDArray, top_x: int) -> Tuple[NDArray, NDArray]:
    if len(observation_array) > 30:
        x_train, y_train = observation_array[20:, 0], observation_array[20:, 1]

        def logre(x: NDArray, w1: float, w0: float, h: float, p: float, off: float) -> NDArray:
            d = 2 * h
            return d / (1 + np.exp(-w1 * (x + off) - w0)) + p
            
        def f(x: NDArray) -> float:
            preds = logre(x_train, x[0], x[1], x[2], x[3], x[4])
            gt = y_train
            loss = sum((preds - gt) * (preds - gt)) / len(y_train)
            return loss

        tx: NDArray = minimize(f, np.array([1/100, 0.0, 0.035, 0.755, 0.0])).x # type:ignore
        return np.array(range(0, top_x)), logre(np.array(range(0, top_x)), tx[0], tx[1],tx[2],tx[3], tx[4]) # type:ignore
    else:
        return np.zeros(0), np.zeros(0)

class HistoryVisualiser:
    def __init__(
            self,
            server: ServerApp,
            max_rounds: int,
            ax: Optional[Axes] = None,
            fig: Optional[Figure] = None,
            watchlist_central: list[Tuple[str,Optional[str]]] = [],
            watchlist_distributed_eval: list[Tuple[str,str]] = [],
            watchlist_distributed_train: list[Tuple[str,str]] = [],
            fit_sigmoid: bool = False,
            xlabel: str = "Total communication rounds",
            ylabel: str = "AUROC",
            title: str = "Training curves"
        ):
        self.max_rounds = max_rounds
        self.ax = ax
        self.fig = fig
        self.watchlist_central = watchlist_central
        self.watchlist_distributed_eval = watchlist_distributed_eval
        self.watchlist_distributed_train = watchlist_distributed_train
        # HACK
        if isinstance(server, ServerApp):
            self.server_ = server
            self.server: AsyncServer# = server._server #type:ignore
            self.history = None
        elif isinstance(server, AsyncHistory):
            self.history = server
            self.server_ = None
            self.server = None
        else: raise ValueError("`server` must be of type ServerApp or AsyncHistory!")

        self.fit_sigmoid = fit_sigmoid
        self.previous_folds: list[AsyncHistory] = []
        self.xlabel, self.ylabel = xlabel,ylabel
        self.title = title
    
    def visualise(self) -> None:
        if self.ax is None or self.fig is None:
            raise Exception("Must set (ax,fig) to visualise history with pyplot!")
        
        # HACK
        self.server = self.server_._server if self.server_ is not None else None #type:ignore
        clear_output(wait = True)
        self.ax.cla()
        
        self.ax.set_xlabel(self.xlabel) # type:ignore
        self.ax.set_ylabel(self.ylabel) # type:ignore
        self.ax.grid(True, "both") # type:ignore

        hists_to_analyse = [self.history if self.history is not None else self.server.history]


        top_x = 0
        bottom_y, top_y = 1e6, 0

        LABELS =  ["mean", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax"]
        main_observation: Optional[NDArray] = None
        for i,hist in enumerate(hists_to_analyse):
            for k,fmt in self.watchlist_central:
                observations: list[Tuple[int, Any]] = []
                if k == "loss":
                    observations = hist.losses_centralized
                elif k in hist.metrics_centralized:
                    observations = hist.metrics_centralized[k]
                if len(observations) == 0: continue
                if type(observations[0][1]) == np.ndarray: observations = [np.concatenate((np.array([o[0]]), o[1])) for o in observations]
                #print ("OBSOBSOB", observations)
                observations_array = np.array(observations)
                top_x = max(top_x, np.max(observations_array[:,0]))
                bottom_y = min(bottom_y, np.min(observations_array[:,1:]))
                top_y    = max(top_y, np.max(observations_array[:,1:]))
                if fmt is not None:
                    print ("YSHAPE", observations_array[:,1:].shape)

                    self.ax.plot(observations_array[:,0], observations_array[:,1:], fmt, zorder=3) # type:ignore
                else:
                    for idx in range(1, observations_array.shape[1]):
                        #print ("PLOTTING W LABEL ",LABELS[idx - 1])
                        self.ax.plot(observations_array[:,0], observations_array[:,idx], zorder=3, label=LABELS[idx - 1]) # type:ignore
                   
                if i == len(hists_to_analyse) - 1 and main_observation is None:
                    main_observation = observations_array

                break
        if self.ax.get_legend() is not None: self.ax.get_legend().remove()
        self.ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))

        c_hist = self.history if self.history is not None else self.server.history
        for k,fmt in self.watchlist_distributed_eval:
            observations_: dict[str, list[tuple[int, Any]]] = {}
            if k == "loss":
                observations_ = c_hist.losses_distributed
            elif k in c_hist.metrics_distributed:
                observations_ = c_hist.metrics_distributed[k]
            if len(observations_) == 0: continue
            for c in observations_:
                if type(observations_[c][0][1]) == np.ndarray: observations_[c] = [ (o[0], np.mean(o[1])) for o in observations_[c]]
                observations_array = np.array(observations_[c])
                top_x = max(top_x, np.max(observations_array[:,0]))
                self.ax.plot(observations_array[:,0], observations_array[:,1], fmt, alpha = 0.5, zorder=2) # type:ignore 
        
        for k,fmt in self.watchlist_distributed_train:
            observations_ = {}
            if k in c_hist.metrics_distributed_fit:
                observations_ = c_hist.metrics_distributed_fit[k]
            if len(observations_) == 0: continue
            for c in observations_:
                if type(observations_[c][0][1]) == np.ndarray: observations_[c] = [ (o[0], np.mean(o[1])) for o in observations_[c]]
                
                observations_array = np.array(observations_[c])
                top_x = max(top_x, np.max(observations_array[:,0]))
                self.ax.plot(observations_array[:,0], observations_array[:,1], fmt, alpha = 0.5, zorder=2) # type:ignore 


        if self.fit_sigmoid and main_observation is not None:
            top_x = min(self.max_rounds, int(1.9 * top_x))
            sig_xs, sig_ys = fit_sigmoid(main_observation, top_x)
            self.ax.plot(sig_xs,sig_ys,"r--", zorder=1) #type:ignore
    
        self.ax.set_xlim(0, top_x) #type:ignore
        self.ax.set_ylim(bottom = bottom_y * 0.95, top = top_y * 1.1) #type:ignore
        self.ax.set_title(self.title) #type:ignore
        display(self.fig)

import tabulate
class CLIVisualiser(HistoryVisualiser):
    def __init__(
            self,
            server: ServerApp,
            max_rounds: int,
            watchlist_central: list[Tuple[str,Optional[str]]] = [],
            watchlist_distributed_eval: list[Tuple[str,str]] = [],
            watchlist_distributed_train: list[Tuple[str,str]] = [],
            title: str = "Training curves"
        ):
        super(CLIVisualiser, self).__init__(server, max_rounds, None, None, watchlist_central, watchlist_distributed_eval,watchlist_distributed_train, title=title)
        self.max_rounds = max_rounds
        self.watchlist_central = watchlist_central
        self.watchlist_distributed_eval = watchlist_distributed_eval
        self.watchlist_distributed_train = watchlist_distributed_train
        # HACK
        if isinstance(server, ServerApp):
            self.server_ = server
            self.server: AsyncServer# = server._server #type:ignore
            self.history = None
        elif isinstance(server, AsyncHistory):
            self.history = server
            self.server_ = None
            self.server = None
        else: raise ValueError("`server` must be of type ServerApp or AsyncHistory!")

        self.previous_folds: list[AsyncHistory] = []
        self.title = title
    
    def visualise(self) -> None:
        # HACK
        self.server: AsyncServer = self.server_._server if self.server_ is not None else None #type:ignore
        clear_output(wait = True)

        c_hist = self.history if self.history is not None else self.server.history
        hists_to_analyse = self.previous_folds + [c_hist]

        # Stats to track: step, current, best, last 10 cnt, last 10 avg, last 50 cnt, last 50 avg, past 50 change

        def analyse(obs: NDArray, n_sm: int = 5, n_lg: int = 15):
            n_obs = len(obs)
            if n_obs < 3: return 0,0,0,0,0,0,0,0
            current_val_ = obs[-1, 1]
            current_val = "{:.2f}".format(current_val_)
            current_step = int(obs[-1,0])
            best_val = "{:.2f}".format(np.max(obs[:,1]))
            prev_val = "{:.2f}".format(obs[-2,1])

            sm_avg_of = min(n_sm, n_obs)
            lg_avg_of = min(n_lg, n_obs)
            sm_avg_idx = obs[-sm_avg_of,0]
            lg_avg_idx = obs[-lg_avg_of,0]            
            sm_avg = "{:.2f}".format(np.mean(obs[-sm_avg_of:,1]))
            lg_avg = "{:.2f}".format(np.mean(obs[-lg_avg_of:,1]))
            lg_delta = "{:.2f}".format(current_val_ - obs[-lg_avg_of,1])

            return [current_step, current_val, best_val, prev_val, int(current_step - sm_avg_idx), sm_avg, int(current_step - lg_avg_idx), lg_avg, lg_delta]

        CENTRAL_SECTION: list[list[Scalar]] = []
        for i,hist in enumerate(hists_to_analyse):
            for k,_ in self.watchlist_central:
                observations: list[Tuple[int, Any]] = []
                if k == "loss":
                    observations = hist.losses_centralized
                elif k in hist.metrics_centralized:
                    observations = hist.metrics_centralized[k]
                if len(observations) == 0: continue
                observations_array = np.array(observations)

                CENTRAL_SECTION.append([k]+ list(analyse(observations_array)))

        DIST_SECTION: list[list[Scalar]] = []
        for k,_ in self.watchlist_distributed_eval:
            observations_: dict[str, list[tuple[int, Any]]] = {}
            if k == "loss":
                observations_ = c_hist.losses_distributed
            elif k in c_hist.metrics_distributed:
                observations_ = c_hist.metrics_distributed[k]
            if len(observations_) == 0: continue
            for i,c in enumerate(observations_):
                observations_array = np.array(observations_[c])
                # TODO make these client ids meaningful
                DIST_SECTION.append([f"{k}_{i}"]+ list(analyse(observations_array)))

        for k,_ in self.watchlist_distributed_train:
            observations_ = {}
            if k in c_hist.metrics_distributed_fit:
                observations_ = c_hist.metrics_distributed_fit[k]
            if len(observations_) == 0: continue
            for i,c in enumerate(observations_):
                observations_array = np.array(observations_[c])
                DIST_SECTION.append([f"{k}_train_{i}"]+list(analyse(observations_array)))

        table_contents = CENTRAL_SECTION + [tabulate.SEPARATING_LINE] + DIST_SECTION
        if len(table_contents) > 2:
            table =tabulate.tabulate(table_contents, headers=["step", "curr", "best", "prev", "sm_cnt", "sm_avg", "lg_cnt", "lg_avg", "delta"], tablefmt="fancy_grid")
            print(table)

class Evaluator:
    def __init__(
            self,
            testloader,
            net: nn.Module, 
            test_fn,
            save_metric: Optional[str] = None,
            maximize_save_metric: bool = False,
            save_dir: str = "baseline_models",
            baseline_name: Optional[str] = None
        ):
        self.testloader = testloader
        self.net = net
        self.test_fn = test_fn
        self.save_metric = save_metric
        self.maximize_save_metric = maximize_save_metric
        self.best_save_metric = -1e6 if maximize_save_metric else 1e6
        self.is_better: Callable[[Any,Any],bool] = (lambda best,cur : cur > best) if maximize_save_metric else (lambda cur,best : cur < best)
        self.save_dir = save_dir
        self.baseline_name = baseline_name
        self.visualiser: Optional[HistoryVisualiser] = None
        
    def set_visualiser(self, vis: HistoryVisualiser):
        self.visualiser = vis

    def central_evaluate_fn(self, server_round: int, parameters_ndarrays: NDArrays, config: dict[str, Scalar]) -> Tuple[float, dict[str, Scalar]]:
        print(f"[CENTRAL EVAL] Received round {server_round}")

        set_parameters(self.net, parameters_ndarrays)
        loss, eval_metrics = self.test_fn(self.net, self.testloader)
        
        if self.visualiser is not None:
            self.visualiser.visualise()

        return loss, eval_metrics