"""Classical baseline and trigonometric comparison adapters."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


def estimator(name, seed=0):
    """Construct a baseline for caller-provided train-standardized features."""
    if name == "lr":
        return LogisticRegression(C=1, solver="lbfgs", max_iter=2000, random_state=seed)
    if name == "svm":
        return SVC(C=5, gamma="scale", probability=True, class_weight="balanced", random_state=seed)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(9,), activation="tanh", solver="adam",
                             alpha=1e-4, learning_rate_init=.001, batch_size=256,
                             max_iter=1000, n_iter_no_change=1000, random_state=seed)
    raise ValueError(f"Unknown classical baseline: {name}")


def trig_features(x, links=()):
    """T1 local trigonometric basis, optionally with T2 adjacent outer products."""
    u = (.25 * np.asarray(x)).astype(np.float32).astype(float)
    phi = np.stack((np.sin(u)*np.cos(u/2), np.sin(u)*np.sin(u/2), np.cos(u)), axis=-1)
    pairs = [np.einsum("ni,nj->nij", phi[:, i], phi[:, j]).reshape(len(phi), 9) for i, j in links]
    return np.column_stack([phi.reshape(len(phi), -1), *pairs])
