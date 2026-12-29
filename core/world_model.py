"""
A small world model that learns only from the bot's own stream.

This is the first learned alternative to the hand-built `model + velocity`
predictor in `core/memory_pipeline.py`.  It is deliberately small: a linear
map per prediction horizon, from the situation at t-h (plus the situation's
context) to the situation at t.  It starts at zero weights, so nothing is
imported from another model.

It runs in **shadow mode** first: it predicts before each update and records
its error beside the hand-built predictor's error.  It does not change the
bot's behaviour until it wins on held-out online errors.

SOURCE: Sutton (1988), "Learning to predict by the methods of temporal
        differences", Machine Learning 3:9-44, doi:10.1007/bf00115009.
SOURCE: Rao & Ballard (1999), "Predictive coding in the visual cortex",
        Nature Neuroscience 2:79-87, doi:10.1038/4580.

# ASSUMPTION: the learning rate, history length and error window.  These are
#             baselines, not measurements; see core/parameters.py.
"""

import collections

import numpy as np

from core.parameters import (
    PREDICTION_HORIZONS_S,
    WORLD_MODEL_ERROR_WINDOW,
    WORLD_MODEL_HISTORY_S,
    WORLD_MODEL_LEARNING_RATE,
)


class OnlineWorldModel:
    """One linear predictor per horizon, updated after every scored sample."""

    def __init__(self, dim, horizons=PREDICTION_HORIZONS_S,
                 learning_rate=WORLD_MODEL_LEARNING_RATE,
                 history_s=WORLD_MODEL_HISTORY_S,
                 error_window=WORLD_MODEL_ERROR_WINDOW):
        self.dim = int(dim)
        self.horizons = tuple(float(h) for h in horizons)
        self.learning_rate = float(learning_rate)
        self.history_s = float(history_s)
        self.history = collections.deque(maxlen=512)
        # x = [situation, context, 1]
        width = self.dim * 2 + 1
        self.weights = {
            h: {"w": np.zeros((self.dim, width)), "b": np.zeros(self.dim)}
            for h in self.horizons
        }
        self.errors = {
            h: {"learned": collections.deque(maxlen=error_window),
                "hand": collections.deque(maxlen=error_window)}
            for h in self.horizons
        }

    def _features(self, situation, context):
        context = (context if context is not None
                   and len(context) == self.dim else situation)
        return np.concatenate([
            np.asarray(situation, dtype=float),
            np.asarray(context, dtype=float),
            [1.0],
        ])

    def _sample_before(self, now, horizon):
        """The stored situation closest to `now - horizon`, or None."""
        target = float(now) - float(horizon)
        tolerance = max(0.25, float(horizon) * 0.25)
        best = None
        best_gap = None
        for at, situation, context in self.history:
            gap = abs(float(at) - target)
            if gap > tolerance:
                continue
            if best_gap is None or gap < best_gap:
                best = (situation, context)
                best_gap = gap
        return best

    def observe(self, situation, context, now, hand_errors=None):
        """
        Score the pre-update prediction on each horizon, then learn from it.

        `situation` is the current pooled descriptor, `context` its slow
        situation, and `hand_errors` the hand-built predictor's error at the
        same horizons.  Returns the learned errors keyed by horizon.
        """
        if len(situation) != self.dim:
            return {}
        current = np.asarray(situation, dtype=float)
        reported = {}

        for horizon in self.horizons:
            sample = self._sample_before(now, horizon)
            if sample is None:
                continue
            past, past_context = sample
            x = self._features(past, past_context)
            weights = self.weights[horizon]
            prediction = np.clip(
                weights["w"].dot(x) + weights["b"], 0.0, 1.0)
            error = float(np.mean(np.abs(prediction - current)))
            self.errors[horizon]["learned"].append(error)
            if hand_errors is not None and horizon in hand_errors:
                self.errors[horizon]["hand"].append(
                    float(hand_errors[horizon]))

            # One stochastic-gradient step on mean absolute error.  The
            # subgradient of |e| is sign(e) / dim; it is clipped by the
            # descriptor's own 0..1 range, so no separate clipping is needed.
            gradient = np.sign(prediction - current) / float(self.dim)
            weights["w"] -= self.learning_rate * np.outer(gradient, x)
            weights["b"] -= self.learning_rate * gradient
            reported[horizon] = error

        self.history.append((
            float(now),
            current.copy(),
            None if context is None else np.asarray(context, dtype=float),
        ))
        return reported

    @staticmethod
    def _mean(values):
        return (float(np.mean(list(values))) if values else None)

    def stats(self):
        out = {}
        for horizon in self.horizons:
            learned = self.errors[horizon]["learned"]
            hand = self.errors[horizon]["hand"]
            learned_mean = self._mean(learned)
            hand_mean = self._mean(hand)
            out[str(horizon)] = {
                "learned": (round(learned_mean, 4)
                            if learned_mean is not None else None),
                "hand": round(hand_mean, 4) if hand_mean is not None else None,
                "samples": len(learned),
                "better": bool(learned_mean is not None
                               and hand_mean is not None
                               and len(learned) >= 20
                               and learned_mean < hand_mean),
            }
        return {"dim": self.dim, "horizons": list(self.horizons),
                "model": out}

    def state(self):
        """Weights only; the history buffer is a short-lived training aid."""
        return {
            "dim": self.dim,
            "horizons": list(self.horizons),
            "weights": {
                str(h): {
                    "w": self.weights[h]["w"].tolist(),
                    "b": self.weights[h]["b"].tolist(),
                }
                for h in self.horizons
            },
        }

    def load_state(self, state):
        if not isinstance(state, dict) or int(state.get("dim", -1)) != self.dim:
            return False
        try:
            for h in self.horizons:
                saved = state["weights"][str(h)]
                w = np.asarray(saved["w"], dtype=float)
                b = np.asarray(saved["b"], dtype=float)
                if w.shape != self.weights[h]["w"].shape:
                    return False
                if b.shape != self.weights[h]["b"].shape:
                    return False
                self.weights[h]["w"] = w
                self.weights[h]["b"] = b
        except (KeyError, TypeError, ValueError):
            return False
        return True
