"""
This module defines the models used in the experiments.
"""

import utils
from estimators import KalmanFilter
from estimators import ParticleFilter


landmarks: list[tuple[float, float]] = [(-15000, 2000), (10000, 10000)]

models: dict = {
    "Position-Based Kalman Filter": {
        "class": KalmanFilter,
        "init-args": (0, 0, utils.kf_position_h_model, 1e9),
        "observations": "position",
    },
    "Position-Based Random-Walk Particle Filter": {
        "class": ParticleFilter,
        "init-args": (
            200,
            utils.pf_random_walk_initializer,
            lambda p: utils.pf_random_walk_motion_model(p, 15),
            utils.pf_position_sensor_model,
        ),
        "observations": "position",
    },
    "Position-Based Kinematics-Aware Particle Filter": {
        "class": ParticleFilter,
        "init-args": (
            1500,
            utils.pf_kinematic_initializer,
            utils.pf_kinematic_motion_model,
            utils.pf_position_sensor_model,
        ),
        "observations": "position",
    },
    "Landmark-Based Kalman Filter": {
        "class": KalmanFilter,
        "init-args": (
            0,
            0,
            lambda x: utils.kf_landmark_h_model(landmarks, x),
            1e9,
        ),
        "observations": "landmarks",
    },
    "Landmark-Based Random-Walk Particle Filter": {
        "class": ParticleFilter,
        "init-args": (
            1500,
            utils.pf_random_walk_initializer,
            lambda p: utils.pf_random_walk_motion_model(p, 75),
            lambda p, z: utils.pf_landmark_sensor_model(landmarks, p, z),
        ),
        "observations": "landmarks",
    },
    "Landmark-Based Kinematics-Aware Particle Filter": {
        "class": ParticleFilter,
        "init-args": (
            1500,
            utils.pf_kinematic_initializer,
            utils.pf_kinematic_motion_model,
            lambda p, z: utils.pf_landmark_sensor_model(landmarks, p, z),
        ),
        "observations": "landmarks",
    },
}
