"""
This module contains adhoc utility functions. It should not depend on
(import) any project internal module to avoid circular dependencies.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy import ndarray
from pandas import DataFrame


lost_t: int = 5 * 60


def distance(x: ndarray, y: ndarray) -> ndarray:
    return np.linalg.norm(x - y, axis=1).reshape(-1, 1)


def gauss(x: ndarray, mu: ndarray, sigma: float) -> ndarray:
    k: float = 1.0 / (sigma * np.sqrt(2 * np.pi))
    r: ndarray = -0.5 * ((x - mu) / sigma) ** 2
    return np.linalg.norm(k * np.exp(r), axis=1)


def kf_landmark_h_model(landmarks: ndarray, x: ndarray) -> ndarray:
    """
    Kalman filter observation model for noisy range measurements.
    """
    n: int = len(landmarks)
    h: ndarray = np.zeros((n, len(x)), dtype=np.float32)
    z = np.zeros((n, 1))

    for i, lm in enumerate(landmarks):
        d: ndarray = distance(x[:2, 0].reshape(1, -1), lm)
        h[i, 0] = (x[0, 0] - lm[0]) / d
        h[i, 1] = (x[1, 0] - lm[1]) / d
        z[i, 0] = d

    return h, z


def kf_position_h_model(x: ndarray) -> tuple[ndarray, ndarray]:
    """
    Kalman filter observation model for noisy position measurements.
    """
    h: ndarray = np.eye(len(x))[:2]
    return h, h @ x


def load_data(file_path: str) -> tuple[ndarray, ndarray, ndarray]:
    """
    Reads the dataset found at `file_path` and returns the observed positions
    and the true positions, in that order.
    """
    dataset: DataFrame = pd.read_csv(file_path, header=None, index_col=False)
    obs_positions: ndarray = dataset.iloc[:, :2].to_numpy()
    obs_landmarks: ndarray = dataset.iloc[:, 2:4].to_numpy()
    true_positions: ndarray = dataset.iloc[:, 4:].to_numpy()
    return obs_positions, obs_landmarks, true_positions


def pf_kinematic_initializer(n: int) -> ndarray:
    """
    Kinematics-aware particle filter initializer. Each particle is a 6-vector
    ``(x, y, vx, vy, ax, ay)``.
    """
    return (1, 1, 0.1, 0.1, 1e-4, 1e-4) * np.random.rand(n, 6)


def pf_kinematic_motion_model(particles: ndarray) -> ndarray:
    """
    Kinematics-aware particle filter motion model.
    """
    n: int = len(particles)
    x, y, vx, vy, ax, ay = particles.T

    x += vx + 0.5 * ax + np.random.normal(0, 10, n)
    y += vy + 0.5 * ay + np.random.normal(0, 10, n)
    vx += ax + np.random.normal(0, 0.5, n)
    vy += ay + np.random.normal(0, 0.5, n)
    ax += np.random.normal(0, 1e-4, n)
    ay += np.random.normal(0, 1e-4, n)

    return np.stack([x, y, vx, vy, ax, ay], 1)


def pf_landmark_sensor_model(
    landmarks: ndarray,
    particles: ndarray,
    z: ndarray,
) -> ndarray:
    """
    Sensor model for a particle filter based on noisy range measurements.
    """
    dist: list[ndarray] = [distance(particles[:, :2], lm) for lm in landmarks]
    prod: float = 1.0
    for i in range(len(dist)):
        prod *= gauss(dist[i], z[0, i], 5)
    return prod


def pf_position_sensor_model(particles: ndarray, z: ndarray) -> ndarray:
    """
    Sensor model for a particle filter based on noisy position measurements.
    """
    return gauss(particles[:, :2], z, 5)


def pf_random_walk_initializer(n: int) -> ndarray:
    """
    Random-walk particle filter initializer.
    """
    return np.random.rand(n, 2)


def pf_random_walk_motion_model(particles: ndarray, scale: float) -> ndarray:
    """
    Random-walk particle filter motion model.
    """
    return particles + np.random.normal(0, scale, particles.shape)


def plot_results(
    x: ndarray,
    z: ndarray,
    h: ndarray = None,
    landmarks: bool = False,
) -> None:
    """
    Plots the given true, observed, and estimated positions.
    """
    legends: list[str] = ["True Positions"]
    plt.plot(x[:, 0], x[:, 1], c="blue", linewidth=0.75)
    if not landmarks:
        legends.append("Observed Positions")
        plt.scatter(z[:, 0], z[:, 1], c="orange", marker=".", s=4)

    if h is not None:
        n: int = len(x)
        legends.append("Estimated Positions")
        plt.plot(h[:n, 0], h[:n, 1], c="green", linewidth=0.75)
        plt.plot(h[n:, 0], h[n:, 1], c="red", linewidth=0.75)

    plt.legend(legends)
    plt.show()
