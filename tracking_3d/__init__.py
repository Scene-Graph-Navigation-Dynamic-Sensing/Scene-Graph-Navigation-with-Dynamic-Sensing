"""tracking_3d: persistent object identities over a posed RGB-D sequence (see README.md).

    from tracking_3d import Tracker, TrackerConfig
    trk = Tracker(TrackerConfig())
    ids = trk.step(frame, detections)        # per frame; tracking_3d.structures.Frame / Detection
"""
from .config import FeatureConfig, TrackerConfig
from .structures import Detection, Frame

__all__ = ["Tracker", "TrackerConfig", "FeatureConfig", "Frame", "Detection", "track_sequence"]


def __getattr__(name):
    # imported on first use, so `python -m tracking_3d.tracker` does not load tracker.py twice
    if name in ("Tracker", "track_sequence"):
        from . import tracker
        return getattr(tracker, name)
    raise AttributeError(name)
