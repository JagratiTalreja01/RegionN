"""Explicit circuit, readout and bounded CPU simulation adapters."""
from itertools import chain

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, Statevector
from scipy.special import expit
from sklearn.metrics import log_loss

from .pooling import edges

GRIDS = {8: (4, 2), 16: (4, 4), 32: (8, 4), 64: (8, 8), 128: (16, 8), 256: (16, 16)}


def resource_counts(width):
    rows, cols = GRIDS[width]
    links = 2 * width - rows - cols
    return {"qubits": width, "angles": 9 * width, "cnot": 3 * links,
            "gates": 11 * width + 3 * links, "observables": width + links}


def topology(width, kind):
    if kind == "aligned":
        return edges(*GRIDS[width])
    if kind == "legacy" and width == 8:
        return edges(2, 4)
    if kind == "separable":
        return []
    raise ValueError("Unsupported width/topology combination")


def circuit(features, theta, *, kind="aligned", scale=.25, uploads=(1,)):
    """Apply RY/RZ before the selected 1-indexed layers."""
    x = np.asarray(features)
    angles = np.asarray(theta)
    n = x.size
    if x.shape != (n,) or angles.shape != (3, n, 3):
        raise ValueError("Expected a feature vector and three layers of local angles")
    uploads = tuple(uploads)
    if not uploads or uploads[0] != 1 or uploads != tuple(sorted(set(uploads))) or uploads[-1] > 3:
        raise ValueError("Uploads must begin at layer 1 and be ordered and unique")
    x = (scale * x).astype(np.float32)
    qc = QuantumCircuit(n)
    links = topology(n, kind)
    for layer, local in enumerate(angles, 1):
        if layer in uploads:
            for i, value in enumerate(x):
                qc.ry(float(value), i)
                qc.rz(float(.5 * value), i)
        for i, (alpha, beta, gamma) in enumerate(local):
            qc.rx(float(alpha), i)
            qc.ry(float(beta), i)
            qc.rz(float(gamma), i)
        for i, j in links:
            qc.cx(i, j)
    return qc


def observables(qc, method="statevector", max_bond=32):
    """Return individual Z and aligned spatial ZZ. Bounded MPS is approximate."""
    n = qc.num_qubits
    if n not in (8, 16):
        raise ValueError("The portable simulator is bounded to 8 or 16 qubits")
    supports = [[i] for i in range(n)] + [list(pair) for pair in edges(*GRIDS[n])]
    if method == "statevector":
        state = Statevector.from_instruction(qc)
        values = [state.expectation_value(Pauli("Z" * len(ids)), qargs=ids).real for ids in supports]
    elif method == "mps":
        from qiskit_aer import AerSimulator
        if not 1 <= max_bond <= 128:
            raise ValueError("Expected a bond cap between 1 and 128")
        probe = qc.copy()
        for k, ids in enumerate(supports):
            probe.save_expectation_value(Pauli("Z" * len(ids)), ids, label=str(k))
        result = AerSimulator(method="matrix_product_state", max_parallel_threads=1,
                              matrix_product_state_max_bond_dimension=max_bond).run(probe).result()
        data = result.data(0)
        values = [data[str(k)] for k in range(len(supports))]
    else:
        raise ValueError("Select statevector or mps")
    return np.asarray(values[:n]), np.asarray(values[n:])


def readout(features, z, zz, *, head):
    """Build a readout vector before head fitting or scaling."""
    n = len(z)
    links = edges(*GRIDS[n])
    prod = np.array([z[i] * z[j] for i, j in links])
    blocks = {"mean-z": ([np.mean(z)],), "z": (z,), "joint": (z, zz),
              "product": (z, prod), "h7": (features, z, prod), "h8": (features, z, zz)}
    return np.asarray(list(chain.from_iterable(blocks[head])))


def spsa_step(theta, objective, rng, step, *, a=.15, c=.1, slow=False):
    """One two-sided perturbation. Supply the RNG and frozen minibatch objective."""
    alpha = a / (step + 1)**.602
    if slow and step > 120:
        alpha = (a / 122**.602) * (122 / (step + 1))**.3
    beta = c / (step + 1)**.101
    delta = rng.choice([-1., 1.], size=theta.shape).astype(np.float32)
    hi = objective((theta + beta * delta).astype(np.float32))
    lo = objective((theta - beta * delta).astype(np.float32))
    return (theta - alpha * ((hi - lo) / (2 * beta)) * delta).astype(np.float32)


def mean_z_objective(x, y, **options):
    """Fixed-sigmoid training loss for a caller-supplied minibatch."""
    def loss(theta):
        scores = [observables(circuit(row, theta, **options))[0].mean() for row in x]
        return log_loss(y, expit(2 * np.asarray(scores)), labels=[0, 1])
    return loss
