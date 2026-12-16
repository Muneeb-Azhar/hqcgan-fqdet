"""Check that the fast PyTorch circuit gives the same outputs and gradients as PennyLane default.qubit.

Usage:  python test_quantum_equivalence.py
"""
import math

import torch

from models import N_QUBITS, Q_DEPTH, circuit_expvals_torch, make_pennylane_qnode


def main():
    torch.manual_seed(0)
    qnode = make_pennylane_qnode(N_QUBITS)
    worst_val, worst_grad = 0.0, 0.0
    for trial in range(5):
        x = (torch.rand(8, N_QUBITS, dtype=torch.float64) * 2 - 1).requires_grad_(True)
        w = (torch.rand(Q_DEPTH, N_QUBITS, dtype=torch.float64) * 2 * math.pi).requires_grad_(True)

        ours = circuit_expvals_torch(x, w)
        ref = torch.stack([torch.stack(list(qnode(x[i], w))) for i in range(x.shape[0])])
        worst_val = max(worst_val, (ours - ref).abs().max().item())

        g_ours = torch.autograd.grad(ours.sum(), (x, w))
        g_ref = torch.autograd.grad(ref.sum(), (x, w))
        worst_grad = max(worst_grad, max((a - b).abs().max().item() for a, b in zip(g_ours, g_ref)))

    print(f"max |value difference|    = {worst_val:.2e}")
    print(f"max |gradient difference| = {worst_grad:.2e}")
    assert worst_val < 1e-10 and worst_grad < 1e-10, "Mismatch between PyTorch circuit and PennyLane"
    print("PASS: PyTorch circuit matches PennyLane default.qubit")


if __name__ == "__main__":
    main()
