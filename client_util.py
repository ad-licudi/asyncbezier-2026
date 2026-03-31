from flwr.common import Metrics, NDArray
from sklearn.metrics import roc_curve, auc, precision_recall_curve #type:ignore
import torch
import numpy as np

def metric_agg(metrics: list[tuple[int, Metrics]]) -> Metrics:
    R: Metrics = {}
    for i, (num_samples, mdict) in enumerate(metrics):
        R[f"num_samples_{i}"] = num_samples
        for k in mdict:
            R[f"{k}_{i}"] = mdict[k]
    return R

def compute_auc(output: torch.Tensor, target: torch.Tensor, idx = 1) -> float:
    N = 1 if len(target.shape) == 1 else target.shape[1]
    y_scores = output.data.cpu().numpy()[:, idx]

    fpr: NDArray
    tpr: NDArray
    target_ys = target.cpu().numpy()
    if N != 1: target_ys = target[:, idx]

    fpr, tpr, _ = roc_curve(target_ys, y_scores) #type:ignore
    roc_auc = auc(fpr, tpr)
    return float(roc_auc) * 100

def compute_multiauc(output: torch.Tensor, target: torch.Tensor) -> bytes:
    if len(target.shape) == 1: target = target.reshape(-1,1)
    N = target.shape[1]

    fpr: NDArray
    tpr: NDArray
    aucs = np.zeros(N + 1)
    output, target = output.data.cpu().numpy(), target.cpu().numpy()
    for idx in range(target.shape[1]):
        y_scores = output[:, idx]

        target_ys = target
        if N != 1: target_ys = target[:, idx]

        fpr, tpr, _ = roc_curve(target_ys, y_scores) #type:ignore
        roc_auc = auc(fpr, tpr)
        aucs[idx + 1] = 0.5 if np.isnan(roc_auc) else roc_auc

    aucs[0] = np.mean(aucs[1:])
    return np.ndarray.tobytes(aucs.astype(np.float64) * 100)

def compute_multiauprc(output: torch.Tensor, target: torch.Tensor) -> bytes:
    if len(target.shape) == 1: target = target.reshape(-1,1)
    N = target.shape[1]

    aucs = np.zeros(N + 1)
    output, target = output.data.cpu().numpy(), target.cpu().numpy()
    for idx in range(target.shape[1]):
        y_scores = output[:, idx]

        target_ys = target
        if N != 1: target_ys = target[:, idx]

        precision, recall, _ = precision_recall_curve(target_ys, y_scores) #type:ignore
        prc_auc = auc(recall, precision)

        aucs[idx + 1] = 0.5 if np.isnan(prc_auc) else prc_auc

    aucs[0] = np.mean(aucs[1:])
    return np.ndarray.tobytes(aucs.astype(np.float64) * 100)


def compute_auprc(output: torch.Tensor, target: torch.Tensor) -> float:
    y_scores = output.data.cpu().numpy()[:, 1]
    recall: NDArray
    precision: NDArray
    precision, recall, _ = precision_recall_curve(target.cpu().numpy(), y_scores) #type:ignore
    prc_auc = auc(recall, precision)
    return float(prc_auc) * 100

def compute_acc(output: torch.Tensor, target: torch.Tensor) -> float:
    preds = torch.argmax(output, dim = 1)
    return 100 * (torch.sum(preds == target).item() / len(preds))
