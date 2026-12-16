"""Validity check (PROTOCOL Section 9): torch circuit == PennyLane; parameter counts of Q and C match."""
import numpy as np
import pennylane as qml
import torch

from heads import circuit, make_head, n_params

torch.manual_seed(0)
for n in (2, 4, 6, 8):
    for ent in (True, False):
        x = (torch.rand(5, n) * 2 - 1) * np.pi
        th, ph = torch.rand(3, n) * 2 * np.pi, torch.rand(3, n) * 2 * np.pi
        dev = qml.device("default.qubit", wires=n)

        @qml.qnode(dev)
        def qn(xx):
            for l in range(3):
                for q in range(n):
                    qml.RY(xx[q], wires=q)
                    qml.RZ(float(th[l, q]), wires=q)
                    qml.RY(float(ph[l, q]), wires=q)
                if ent:
                    if n == 2:
                        qml.CNOT(wires=[0, 1])
                    else:
                        for q in range(n):
                            qml.CNOT(wires=[q, (q + 1) % n])
            return [qml.expval(qml.PauliZ(q)) for q in range(n)]

        ref = np.array([np.array(qn(xi.numpy())) for xi in x])
        got = circuit(x, th, ph, ent).numpy()
        print(f"n={n} entangle={ent}: max |torch - pennylane| = {np.abs(ref - got).max():.2e}")
        assert np.abs(ref - got).max() < 1e-5
for n in (2, 4, 6, 8):
    pq, pc = n_params(make_head("Q", 1792, n)), n_params(make_head("C", 1792, n))
    print(f"n={n}: Q params {pq:,}  C params {pc:,}  Qnoent {n_params(make_head('Qnoent', 1792, n)):,}")
    assert pq == pc
print("LP params", n_params(make_head("LP", 1792)))
print("ALL CHECKS PASSED")
