"""Reference implementation of the small-angle estimator, separate from archived replay."""
from math import isfinite


def estimate(samples):
    """Yield signed force in N for (contact, disturbance_Nm, position_mm) samples.

    The first detected sample of each contact sets the moment reference.
    Supply disturbances in moment units with the observer sign convention.
    Position and disturbance can be missing outside contact.
    """
    reference = None
    for contact, disturbance, position in samples:
        if not contact:
            reference = None
            yield 0.0
            continue
        if not isfinite(disturbance) or not isfinite(position) or position <= 0:
            raise ValueError("Contact requires a finite moment and positive finite position.")
        if reference is None:
            reference = disturbance
        yield (reference - disturbance) / (position * 0.001)
