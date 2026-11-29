"""BrainLEAP: fMRI signals paired with atlas-defined spatial supports."""

__version__ = "0.1.0"


def build_encoder(config):
    from .models import build_encoder as build

    return build(config)
