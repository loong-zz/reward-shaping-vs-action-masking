"""Episode reset helpers shared by training and evaluation."""

from __future__ import annotations


def reset_episode(env, egt):
    """Reset EGT *before* the environment builds its first observation.

    ``DisasterSim.reset()`` immediately calls ``_build_observations()``, which
    reads the current EGT signal/lambda through the hooks.  Resetting EGT
    afterwards would leave the first observation of every episode using the
    previous episode's evolved p/lambda.  This helper enforces the intended
    order: uniform p and lambda_anchor from the first step onward.
    """
    egt.reset()
    return env.reset()
