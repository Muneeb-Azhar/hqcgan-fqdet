"""HQCGAN re-implementation (PyTorch), following Hunbuli et al. 2025, Sec. III.B-C and Fig. 1-2.

Generator: z(100) -> Dense 4x4x512 -> ConvT 256,128,64,32 (BN + LeakyReLU) -> ConvT 3 + tanh = 128x128x3.
Discriminator body: Conv 4x4/2 with 64,128,256 filters -> 16x16x256, LeakyReLU(0.2), dropout 0.3,
BatchNorm on the deeper blocks. Then one of four heads (the only thing that differs between arms):

  classical  : Flatten -> Dense(1)                                  (paper's DCGAN baseline)
  hqcgan     : Flatten -> Dense(6) -> tanh -> VQC(6 qubits, depth 2) -> Dense(1)   (paper's model)
  matched    : Flatten -> Dense(6) -> tanh -> Dense(6) -> tanh -> Dense(1)  (circuit swapped for a classical layer)
  bottleneck : Flatten -> Dense(6) -> tanh -> Dense(1)              (no circuit, no replacement)

The sigmoid is folded into BCEWithLogitsLoss (numerically identical to Dense(1)+sigmoid+BCE).

Quantum circuit (Fig. 2): AngleEmbedding with RY rotations, then 2 layers of
[RY(w) on every qubit, CNOT(i, i+1) for i = 0..4, CNOT(5, 0)], then <Z> on every qubit.
This equals qml.AngleEmbedding(rotation="Y") + qml.BasicEntanglerLayers(rotation=qml.RY).

Two backends compute the same circuit:
  "torch"     : exact state-vector simulation written in PyTorch (fast on GPU, default).
  "pennylane" : qml.qnn.TorchLayer on default.qubit (the paper's tooling; slower).
Their equality is checked by test_quantum_equivalence.py.
"""
import math

import torch
import torch.nn as nn

N_QUBITS = 6
Q_DEPTH = 2
ARMS = ("classical", "hqcgan", "matched", "bottleneck")
HEAD_NORMS = ("none", "layernorm")


# ---------------------------------------------------------------- quantum layer (torch)
def _apply_ry(state, theta, wire):
    """state: (B, 2, ..., 2) real; theta: (B,) or scalar tensor. Applies RY(theta) on `wire`."""
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    ax = wire + 1
    st = state.movedim(ax, -1)  # (..., 2)
    a0, a1 = st[..., 0], st[..., 1]
    shape = (-1,) + (1,) * (a0.dim() - 1)
    if c.dim() > 0:
        c, s = c.reshape(shape), s.reshape(shape)
    new0 = c * a0 - s * a1
    new1 = s * a0 + c * a1
    return torch.stack([new0, new1], dim=-1).movedim(-1, ax)


def _apply_cnot(state, control, target):
    ca, ta = control + 1, target + 1
    st = state.movedim((ca, ta), (1, 2))  # (B, c, t, rest...)
    out = torch.stack([st[:, 0], st[:, 1].flip(1)], dim=1)
    return out.movedim((1, 2), (ca, ta))


def circuit_expvals_torch(x, weights):
    """x: (B, n) angles; weights: (depth, n). Returns (B, n) <Z_i>. All gates are real, so the state is real."""
    b, n = x.shape
    state = torch.zeros((b,) + (2,) * n, dtype=x.dtype, device=x.device)
    state[(slice(None),) + (0,) * n] = 1.0
    for q in range(n):
        state = _apply_ry(state, x[:, q], q)
    for layer in range(weights.shape[0]):
        for q in range(n):
            state = _apply_ry(state, weights[layer, q], q)
        if n == 2:
            state = _apply_cnot(state, 0, 1)
        elif n > 2:
            for q in range(n):
                state = _apply_cnot(state, q, (q + 1) % n)
    probs = state.pow(2)
    out = []
    for q in range(n):
        p = probs.movedim(q + 1, 1).reshape(b, 2, -1).sum(-1)
        out.append(p[:, 0] - p[:, 1])
    return torch.stack(out, dim=1)


class QuantumLayerTorch(nn.Module):
    def __init__(self, n_qubits=N_QUBITS, depth=Q_DEPTH):
        super().__init__()
        # PennyLane TorchLayer default init: uniform on [0, 2*pi)
        self.weights = nn.Parameter(torch.rand(depth, n_qubits) * 2 * math.pi)

    def forward(self, x):
        return circuit_expvals_torch(x, self.weights)


def make_pennylane_qnode(n_qubits=N_QUBITS):
    import pennylane as qml

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def qnode(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.BasicEntanglerLayers(weights, wires=range(n_qubits), rotation=qml.RY)
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    return qnode


class QuantumLayerPennyLane(nn.Module):
    def __init__(self, n_qubits=N_QUBITS, depth=Q_DEPTH):
        super().__init__()
        import pennylane as qml

        self.layer = qml.qnn.TorchLayer(make_pennylane_qnode(n_qubits), {"weights": (depth, n_qubits)})

    def forward(self, x):
        return self.layer(x)


# ---------------------------------------------------------------- GAN
class Generator(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(z_dim, 4 * 4 * 512, bias=False), nn.BatchNorm1d(4 * 4 * 512), nn.LeakyReLU(0.2))
        chans = [512, 256, 128, 64, 32]
        blocks = []
        for cin, cout in zip(chans[:-1], chans[1:]):
            blocks += [nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2)]
        blocks += [nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Tanh()]
        self.net = nn.Sequential(*blocks)

    def forward(self, z):
        return self.net(self.fc(z).view(-1, 512, 4, 4))


class Discriminator(nn.Module):
    def __init__(self, arm="classical", q_backend="torch", dropout=0.3, head_norm="none"):
        super().__init__()
        assert arm in ARMS, arm
        assert head_norm in HEAD_NORMS, head_norm
        self.arm = arm
        self.body = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(0.2), nn.Dropout(dropout),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2), nn.Dropout(dropout),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.LeakyReLU(0.2), nn.Dropout(dropout),
            nn.Flatten(),
        )
        feat = 256 * 16 * 16
        if arm == "classical":
            self.head = nn.Linear(feat, 1)
        else:
            # Dense(65,536 -> 6) pre-activations grow to |x| ~ 20-160 during training, tanh saturates to
            # +-1 for every image, the head's output becomes constant and both D and G stop learning.
            # "layernorm" rescales the 6 pre-activations per image before tanh (same 12 extra params in
            # every non-classical arm, so the arms stay matched). "none" is the paper's head as written.
            layers = [nn.Linear(feat, N_QUBITS)]
            if head_norm == "layernorm":
                layers.append(nn.LayerNorm(N_QUBITS))
            layers.append(nn.Tanh())
            if arm == "hqcgan":
                layers.append(QuantumLayerTorch() if q_backend == "torch" else QuantumLayerPennyLane())
            elif arm == "matched":
                layers += [nn.Linear(N_QUBITS, N_QUBITS), nn.Tanh()]
            layers.append(nn.Linear(N_QUBITS, 1))
            self.head = nn.Sequential(*layers)

    def forward(self, x):
        """Returns logits; sigmoid(logit) = P(real)."""
        return self.head(self.body(x)).squeeze(1)


def keras_like_init(m):
    """Glorot-uniform weights and zero biases, the Keras defaults the paper's TF code would have used."""
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
