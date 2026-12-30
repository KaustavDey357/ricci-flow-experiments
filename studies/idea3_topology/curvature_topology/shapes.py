"""Point clouds whose topology is known, two classes each. truth = (Betti-0, Betti-1) per class and Betti-0 of the union."""
import numpy as np


def _ring(rng, n, r=1.0):
    t = rng.uniform(0, 2 * np.pi, n)
    return np.stack([r * np.cos(t), r * np.sin(t), 0 * t], 1)


def _sphere(rng, n, r=1.0):
    v = rng.normal(size=(n, 3))
    return r * v / np.linalg.norm(v, axis=1, keepdims=True)


def linked_rings(rng, n, noise=0.05):
    a = _ring(rng, n // 2)
    b = _ring(rng, n - n // 2)[:, [0, 2, 1]] + [1, 0, 0]
    return np.concatenate([a, b]) + rng.normal(0, noise, (n, 3))


def ring_in_sphere(rng, n, noise=0.03):
    return np.concatenate([_sphere(rng, n // 2), _ring(rng, n - n // 2, 0.5)]) + rng.normal(0, noise, (n, 3))


def touching_spheres(rng, n, noise=0.03):
    return np.concatenate([_sphere(rng, n // 2), _sphere(rng, n - n // 2) + [2, 0, 0]]) + rng.normal(0, noise, (n, 3))


def nested_spirals(rng, n, noise=0.02, turns=1.5):
    t = np.sqrt(rng.uniform(0.04, 1, n)) * turns * 2 * np.pi
    s = np.where(np.arange(n) < n // 2, 1, -1)
    return s[:, None] * np.stack([t * np.cos(t), t * np.sin(t)], 1) / (turns * 2 * np.pi) + rng.normal(0, noise, (n, 2))


SHAPES = {"linked_rings": (linked_rings, ((1, 1), (1, 1), 2)),
          "ring_in_sphere": (ring_in_sphere, ((1, 0), (1, 1), 2)),
          "touching_spheres": (touching_spheres, ((1, 0), (1, 0), 1)),
          "nested_spirals": (nested_spirals, ((1, 0), (1, 0), 2))}


def make(name, n, seed):
    X = SHAPES[name][0](np.random.default_rng(seed), n)
    return X.astype(np.float32), (np.arange(n) >= n // 2).astype(np.int64)
