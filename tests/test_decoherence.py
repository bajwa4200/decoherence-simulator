import numpy as np
from decoherence.core import apply_t1, apply_t2

def test_t1_reduces_excited():
    rho = np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=complex)
    out = apply_t1(rho, 1.0, 0.5)
    assert out[1, 1].real <= rho[1, 1].real
