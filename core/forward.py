"""
A forward model of what an action will do to the next picture - the first
piece of `M2`'s prediction half.

Wolpert, Miall & Kawato (1998) put the point plainly: the brain carries
internal models that predict the sensory consequence of a motor command, and
the error between prediction and outcome is what keeps the model calibrated.
This is the smallest version of that idea for the bot: a zero-initialised
linear map per action, trained online from its own transitions.  No external
weights, no pretraining (DATA-7).

What is predicted is a compact visual summary of the frame, not pixels: mean
and spread of each channel, brightness, and how much of the middle is
coloured.  The picture itself is still dropped after the frame (IO-5).

The model runs in shadow: `run_world.py` records its error but does not yet
let it choose the action.
"""

import collections

import numpy as np


FEATURE_DIM = 8


def frame_feature(frame):
    """
    A fixed summary of one BGR frame, all components in 0..1.

    Mean and standard deviation per channel, overall brightness, and the
    fraction of the central strip that carries colour (a thing close by).
    This is a pre-attentive measurement (IO-7); no category, no name.
    """
    data = np.asarray(frame, dtype=np.float64) / 255.0
    if data.ndim != 3 or data.shape[2] < 3:
        return np.zeros(FEATURE_DIM)
    means = data[:, :, :3].mean(axis=(0, 1))
    spreads = data[:, :, :3].std(axis=(0, 1))
    brightness = float(data[:, :, :3].mean())
    width = data.shape[1]
    centre = data[:, int(width * 0.40):int(width * 0.60), :3]
    span = centre.max(axis=2) - centre.min(axis=2)
    coloured = float((span > 0.08).mean())
    return np.concatenate([means, spreads, [brightness, coloured]])


class ForwardModel:
    """
    One linear predictor per action: next_feature ~ W [feature, 1].

    `observe` is the only way it learns, and it learns without a pause: the
    prediction is made, the action happens, the outcome arrives, the weights
    move a step.  `predict` is separate so a caller can look before acting.
    """

    def __init__(self, dim=FEATURE_DIM, rate=0.05, history=200):
        self.dim = int(dim)
        self.rate = float(rate)
        self.history = int(history)
        self.weights = {}
        self.errors = collections.defaultdict(list)

    def _weight(self, action):
        if action not in self.weights:
            self.weights[action] = np.zeros((self.dim, self.dim + 1))
        return self.weights[action]

    def predict(self, feature, action):
        """What the next feature should be, from this one and the action."""
        vector = np.append(np.asarray(feature, dtype=np.float64), 1.0)
        return self._weight(action) @ vector

    def observe(self, feature, action, outcome):
        """
        One transition: predict, compare, take a gradient step.

        Returns the mean squared error *before* the step, so the caller can
        watch learning happen rather than only its result.
        """
        vector = np.append(np.asarray(feature, dtype=np.float64), 1.0)
        target = np.asarray(outcome, dtype=np.float64)
        weights = self._weight(action)
        prediction = weights @ vector
        error = float(np.mean((prediction - target) ** 2))
        weights -= self.rate * np.outer(prediction - target, vector)
        self.errors[action].append(error)
        del self.errors[action][:-self.history]
        return error

    def mean_error(self, action=None, last=50):
        """Recent mean error, for one action or all of them."""
        if action is not None:
            values = self.errors.get(action, [])[-last:]
            return float(np.mean(values)) if values else None
        values = [value for rows in self.errors.values()
                  for value in rows[-last:]]
        return float(np.mean(values)) if values else None
