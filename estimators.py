"""
This module defines the state estimators used in the experiments.
"""

import abc
from typing import Callable

import numpy as np
from numpy import ndarray


class BayesianFilter(abc.ABC):
    """
    Abstract base class for Bayesian filters.
    """

    @property
    @abc.abstractmethod
    def state(self) -> tuple[float, float]:
        """
        Returns the most likely estimate of the state.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def predict(self) -> None:
        """
        Predicts the next state.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def update(self, z: ndarray) -> None:
        """
        Corrects the current state estimate using the given measurement.
        """
        raise NotImplementedError


class KalmanFilter(BayesianFilter):
    def __init__(self, x: float, y: float, h: Callable, sigma: float):
        # State estimate.
        self.x: ndarray = np.float32([[x, y, 0, 0, 0, 0]]).T
        # Covariance matrix.
        self.p: ndarray = sigma * np.eye(len(self.x))
        # State transition matrix.
        self.f: ndarray = np.float32(
            [
                [1, 0, 1, 0, 0.5, 0],
                [0, 1, 0, 1, 0, 0.5],
                [0, 0, 1, 0, 1, 0],
                [0, 0, 0, 1, 0, 1],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
        )
        # Observation projection function.
        self.h: Callable = h
        # Measurement noise.
        h, _ = self.h(self.x)
        self.r: ndarray = sigma * np.eye(h.shape[0])
        # Identity matrix.
        self.eye: ndarray = np.eye(h.shape[1])

    @property
    def state(self):
        return self.x[0][0], self.x[1][0]

    def predict(self):
        self.x = self.f @ self.x
        self.p = self.f @ self.p @ self.f.T

    def update(self, z: ndarray):
        h, z_hat = self.h(self.x)
        s: ndarray = h @ self.p @ h.T + self.r
        k: ndarray = self.p @ h.T @ np.linalg.inv(s)

        self.x += k @ (z.T - z_hat)
        self.p = (self.eye - k @ h) @ self.p


class ParticleFilter(BayesianFilter):
    def __init__(
        self,
        n: int,
        initializer: Callable[[int], ndarray],
        u_model: Callable[[ndarray], ndarray],
        z_model: Callable[[ndarray, ndarray], ndarray],
    ):
        self.n: int = n
        self.u_model: Callable[[ndarray], ndarray] = u_model
        self.z_model: Callable[[ndarray, ndarray], ndarray] = z_model
        self.particles: ndarray = initializer(n)
        self.weights: ndarray = np.ones(n) / n
        self.range = range(n)

    @property
    def state(self) -> tuple[float, float]:
        w: ndarray = self.weights.reshape(-1, 1)
        return tuple(np.sum(self.particles * w, 0))[:2]

    def predict(self) -> None:
        self.particles = self.u_model(self.particles)

    def update(self, z: ndarray) -> None:
        self.weights = self.z_model(self.particles, z) + 1e-32
        self.weights /= np.sum(self.weights)
        # Resampling.
        idx: ndarray = np.random.choice(self.range, self.n, p=self.weights)
        self.particles = self.particles[idx]
