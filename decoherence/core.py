import numpy as np

def apply_t1(rho: np.ndarray, dt: float, t1: float) -> np.ndarray:
    gamma = 1 - np.exp(-dt / max(t1, 1e-9))
    excited = rho[1, 1] * (1 - gamma)
    return np.array([[1 - excited, 0], [0, excited]], dtype=complex)

def apply_t2(rho: np.ndarray, dt: float, t2: float) -> np.ndarray:
    decay = np.exp(-dt / max(t2, 1e-9))
    off = rho[0, 1] * decay
    return np.array([[rho[0, 0], off], [np.conj(off), rho[1, 1]]], dtype=complex)
