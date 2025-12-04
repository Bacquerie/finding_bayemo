"""
This script generates synthetic data for the final project and is only meant
to be run once: at the very beginning.
"""

import csv
import math
import random


class Bayemo:
    def __init__(self, x: float, y: float, theta: float):
        self.x, self.y, self.orientation = x, y, theta

    def move(self, speed: float, steering: float) -> None:
        self.orientation = (self.orientation + steering) % (2 * math.pi)
        self.x += speed * math.cos(self.orientation)
        self.y += speed * math.sin(self.orientation)


if __name__ == "__main__":
    landmarks: list[tuple[float, float]] = [(-15000, 2000), (10000, 10000)]
    rover: Bayemo = Bayemo(0, 0, math.radians(45))
    data: list[list[float]] = []

    # Rover simulation.
    for _ in range(3600):
        # Kinematics.
        speed: float = random.normalvariate(5, 1.5)
        steering: float = random.normalvariate(math.radians(0.025), 0.01)
        rover.move(speed, steering)
        # True positions (not for analysis).
        x: float = rover.x
        y: float = rover.y
        # Observations of position and landmarks.
        obs_x: float = random.normalvariate(x, 15.0)
        obs_y: float = random.normalvariate(y, 15.0)
        dist_l1: float = math.hypot(x - landmarks[0][0], y - landmarks[0][1])
        dist_l1 = random.normalvariate(dist_l1, 15.0)
        dist_l2: float = math.hypot(x - landmarks[1][0], y - landmarks[1][1])
        dist_l2 = random.normalvariate(dist_l2, 15.0)
        # Data collection.
        data.append([obs_x, obs_y, dist_l1, dist_l2, x, y])

    # Missing data simulation.
    for _ in range(20):
        i: int = random.randint(0, 3600 - 1)
        length: int = random.randint(0, 10)
        for j in range(i, i + length):
            data[j][:4] = [math.nan, math.nan, math.nan, math.nan]

    # Save rover data.
    with open("data.csv", "w", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerows(data)
