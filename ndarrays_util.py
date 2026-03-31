import numpy as np
from flwr.common import Number, NDArrays, NDArray
from typing import Tuple

def ndarrays_mult(s: Number, A: NDArrays):
    return [s * a for a in A]

def ndarrays_sub(A: NDArrays, B: NDArrays):
    return [ a - b for a,b in zip(A,B)]

def ndarrays_add(A: NDArrays, B: NDArrays):
    return [ a + b for a,b in zip(A,B)]

def ndarrays_hadamard(A: NDArrays, B: NDArrays):
    return [ a * b for a,b in zip(A,B)]

def ndarrays_l2_dist(A: NDArrays, B: NDArrays):
    Aflat = np.concatenate([a.flatten() for a in A])
    Bflat = np.concatenate([b.flatten() for b in B])
    return float(np.linalg.norm(Aflat - Bflat))

def vector_gradientsurgery(A: NDArray, B: NDArray, threshold: float = 0):
    assert len(A.shape) == 1 and B.shape == A.shape, "A,B must be vectors of equal dimension!"
    AdotB = A @ B
    if (A @ A) < 1e-8 or (B @ B) < 1e-8: return A
    #print ("BB", B @ B, "AA", A @ A)
    cos_angle = AdotB / (np.sqrt(B @ B) * np.sqrt(A @ A))
    if cos_angle >= threshold: return A
            

    Aproj = B * AdotB / (B @ B)
    #print ("ADJ SIZE", Aproj @ Aproj)
    return A - Aproj


def ndarray_gradientsurgery(A: NDArray, B: NDArray, threshold: float = 0):
    """
        If A  and  B  are  in  conflict (there is a >pi/2 angle between them),
        returns  A  projected  into  the orthogonal complement of B.  Otherwise
        returns A.

        If   A,B  are  (n > 1)-dimensional,    projection   will  be  performed
        channel-wise.
    """
    if len(A.shape) == 1: return vector_gradientsurgery(A, B, threshold)
    A_ = np.zeros(A.shape)
    for i in range(len(A)):
        A_[i] = vector_gradientsurgery(A[i].flatten(), B[i].flatten(), threshold).reshape(A_[i].shape)
    return A_

def ndarrays_gradientsurgery(A: NDArrays, B: NDArrays, threshold: float = 0):
    return [ndarray_gradientsurgery(a,b,threshold) for a,b in zip(A,B)]

def ndarrays_meansquare(A: NDArrays):
    return float(np.mean(np.concatenate([ np.power(a.flatten(), 2) for a in A ])))

def angle_between_ndarrays(A: NDArrays, B: NDArrays):
    Aflat = np.concatenate([a.flatten() for a in A])
    Bflat = np.concatenate([b.flatten() for b in B])

    cos_angle = (Aflat @ Bflat) / (np.sqrt(Aflat @ Aflat) * np.sqrt(Bflat @ Bflat))
    angle = np.arccos(cos_angle)

    return float(angle)

def ndarray_norm_dist(A: NDArrays, B: NDArrays) -> Tuple[float, float]:
    Aflat = np.concatenate([a.flatten() for a in A])
    Bflat = np.concatenate([b.flatten() for b in B])
    Anorm, Bnorm = np.sqrt(Aflat @ Aflat), np.sqrt(Bflat @ Bflat)
    Bflat = Anorm * Bflat / Bnorm
    delta = Aflat - Bflat

    return float(np.sqrt(delta @ delta)), float(Anorm)
