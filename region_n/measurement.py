"""Offline ideal shots, synthetic noise and readout correction."""
import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from .circuits import topology


def depolarizing(single, two):
    """Explicit gate-level sensitivity model for RX/RY/RZ and CX."""
    model = NoiseModel()
    for rate, width, gates in [(single, 1, ["rx", "ry", "rz"]), (two, 2, ["cx"])]:
        if rate:
            model.add_all_qubit_quantum_error(depolarizing_error(rate, width), gates)
    return model


def sampled_observables(qc, shots, seed, *, noise=None):
    n = qc.num_qubits
    if n not in (8, 16) or not 1 <= shots <= 8192:
        raise ValueError("Use 8 or 16 qubits and 1–8192 shots")
    measured = qc.copy()
    measured.measure_all()
    sim = AerSimulator(method="statevector", max_parallel_threads=1, noise_model=noise)
    counts = sim.run(measured, shots=shots, seed_simulator=seed).result().get_counts()
    links = topology(n, "aligned")
    out = np.zeros(n + len(links))
    for key, count in counts.items():
        z = np.asarray([1 - 2 * int(bit) for bit in reversed(key)])
        out += count * np.r_[z, [z[i] * z[j] for i, j in links]]
    return out / shots


def correct_parities(observed, zero_flip, one_flip, links):
    """Invert an independent asymmetric readout channel on parity moments."""
    a = np.asarray(zero_flip)
    b = np.asarray(one_flip)
    alpha = 1 - a - b
    n = len(alpha)
    y = np.asarray(observed)
    if a.shape != b.shape or np.any(np.abs(alpha) < 1e-8):
        raise ValueError("Invalid or singular per-wire calibration")
    shift = b - a
    z = (y[..., :n] - shift) / alpha
    joint = [
        (y[..., n+k] - alpha[i]*shift[j]*z[..., i] -
         shift[i]*alpha[j]*z[..., j] - shift[i]*shift[j]) / (alpha[i]*alpha[j])
        for k, (i, j) in enumerate(links)
    ]
    return np.concatenate([z, np.stack(joint, axis=-1)], axis=-1)
