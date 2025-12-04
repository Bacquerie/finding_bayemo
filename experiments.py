"""
This script runs the estimation and prediction experiments on the collected
data, using all available models in `models.py`.
"""

import numpy as np
from numpy import ndarray

import utils
from estimators import BayesianFilter
from models import models


np.set_printoptions(precision=6, suppress=True)


if __name__ == "__main__":
    # Initialization.
    x_obs, lm_dist, x_gt = utils.load_data("data.csv")
    m, n = x_gt.shape

    for name in models:
        cls, args, obs_type = models[name].values()
        tracker: BayesianFilter = cls(*args)
        estimates: ndarray = np.zeros((m + utils.lost_t, n))

        z: ndarray = x_obs if obs_type == "position" else lm_dist
        are_landmarks: bool = obs_type == "landmarks"

        # State estimation with collected observations.
        for i, z_i in enumerate(z):
            tracker.predict()
            if not np.any(np.isnan(z_i)):
                tracker.update(np.float32([z_i]))
            estimates[i] = tracker.state

        # Prediction of the next 5 minutes.
        for i in range(m, m + utils.lost_t):
            tracker.predict()
            estimates[i] = tracker.state

        # Plotting results.
        utils.plot_results(x_gt, z, estimates, are_landmarks)

        # Predicted position of the rover after 5 minutes.
        error: float = np.linalg.norm(x_gt - estimates[:m])
        print(name)
        print("Predicted position at time t = 3900:", tracker.state)
        print("Estimation error:", error)
        print("#" * 50)
