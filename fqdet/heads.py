"""Detector heads for FQ-Det (PROTOCOL.md, Section 5).

All heads take standardised 1,792-d foundation features and return one logit (P(fake) = sigmoid(logit)).
  Q       : Linear(d->n) -> LayerNorm(n) -> pi*tanh -> n-qubit re-uploading circuit -> <Z_i> -> Linear(n->1)
  Qnoent  : same circuit without CNOT gates
  C       : same front end -> classical ring block with exactly the circuit's parameter count -> Linear(n->1)
  LP      : Linear(d->1)
The circuit is simulated exactly as a complex state vector.
"""
import math

import torch
import torch.nn as nn

LAYERS = 3


# ---------------------------------------------------------------- exact state-vector simulator
def _apply_1q(state, u, wire):
    """state: (B, 2, ..., 2) complex; u: (2, 2) or (B, 2, 2) complex."""
    ax = wire + 1
    st = state.movedim(ax, -1)
    if u.dim() == 2:
        out = st @ u.transpose(0, 1)
    else:
        shp = st.shape
        out = torch.einsum("b...j,bij->b...i", st.reshape(shp[0], -1, 2), u).reshape(shp)
    return out.movedim(-1, ax)


def _ry(a):
    c, s = torch.cos(a / 2), torch.sin(a / 2)
    z = torch.zeros_like(c)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex64) + 0 * z[..., None, None]


def _rz(a):
    e = torch.exp(-0.5j * a.to(torch.complex64))
    z = torch.zeros_like(e)
    return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)


def _cnot(state, control, target):
    ca, ta = control + 1, target + 1
    st = state.movedim((ca, ta), (1, 2))
    out = torch.stack([st[:, 0], st[:, 1].flip(1)], dim=1)
    return out.movedim((1, 2), (ca, ta))


def circuit(x, theta, phi, entangle=True):
    """x: (B, n) angles; theta, phi: (L, n). Per layer: RY(x_i), RZ(theta_li), RY(phi_li) on each qubit, then CNOT ring.
    Returns (B, n) expectation values <Z_i>."""
    b, n = x.shape
    state = torch.zeros((b,) + (2,) * n, dtype=torch.complex64, device=x.device)
    state[(slice(None),) + (0,) * n] = 1.0
    for l in range(theta.shape[0]):
        for q in range(n):
            state = _apply_1q(state, _ry(x[:, q]), q)
            state = _apply_1q(state, _rz(theta[l, q]), q)
            state = _apply_1q(state, _ry(phi[l, q]), q)
        if entangle:
            if n == 2:
                state = _cnot(state, 0, 1)
            else:
                for q in range(n):
                    state = _cnot(state, q, (q + 1) % n)
    probs = state.abs().pow(2)
    return torch.stack([(lambda p: p[:, 0] - p[:, 1])(probs.movedim(q + 1, 1).reshape(b, 2, -1).sum(-1))
                        for q in range(n)], dim=1)


# ---------------------------------------------------------------- heads
class Front(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.lin, self.ln = nn.Linear(d, n), nn.LayerNorm(n)

    def forward(self, f):
        return math.pi * torch.tanh(self.ln(self.lin(f)))


class QuantumHead(nn.Module):
    def __init__(self, d, n=4, layers=LAYERS, entangle=True):
        super().__init__()
        self.front, self.entangle = Front(d, n), entangle
        self.theta = nn.Parameter(torch.rand(layers, n) * 2 * math.pi)
        self.phi = nn.Parameter(torch.rand(layers, n) * 2 * math.pi)
        self.out = nn.Linear(n, 1)

    def forward(self, f):
        return self.out(circuit(self.front(f), self.theta, self.phi, self.entangle)).squeeze(1)


class ClassicalHead(nn.Module):
    """Same front end; per layer h_i <- tanh(u_li * x_i + v_li * h_(i-1 mod n)); 2*n*layers params = circuit's."""

    def __init__(self, d, n=4, layers=LAYERS):
        super().__init__()
        self.front = Front(d, n)
        self.u = nn.Parameter(torch.empty(layers, n).uniform_(-1, 1))
        self.v = nn.Parameter(torch.empty(layers, n).uniform_(-1, 1))
        self.out = nn.Linear(n, 1)

    def forward(self, f):
        x = self.front(f)
        h = torch.zeros_like(x)
        for l in range(self.u.shape[0]):
            h = torch.tanh(self.u[l] * x + self.v[l] * torch.roll(h, 1, dims=1))
        return self.out(h).squeeze(1)


class LinearProbe(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, 1)

    def forward(self, f):
        return self.lin(f).squeeze(1)


def make_head(kind, d, n=4):
    return {"Q": lambda: QuantumHead(d, n), "Qnoent": lambda: QuantumHead(d, n, entangle=False),
            "C": lambda: ClassicalHead(d, n), "LP": lambda: LinearProbe(d)}[kind]()


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
