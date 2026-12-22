"""Object-object relations between scene-graph nodes: on, in, near, mounted_on.

The inference part of RelateAnything3D (https://github.com/piumalnipun9/RelateAnything3D, AGPL-3.0): RelateAnything's
relation head fine-tuned on 3RScan on top of the frozen DINOv3 ViT-S+/16 that perception already runs, with a 3D
branch fed by metric cues from the tracks' voxel shapes, and floor / ceiling / wall regions from depth.

  stage.py        RelationStage: the pipeline stage (main.py, configs/relations.yaml)
  infer.py        RelateAnything3D: frames in, scored pairs out, pooled into a graph
  model.py        loading the head (feature adapter, Geo3D 3D branch, forward hooks)
  geometry3d.py   the 18 pairwise 3D cues
  structure.py    floor / ceiling / wall regions from depth
  graph.py        per-frame scores -> edges (thresholds from 3RScan validation scans)
  regions.py, vocab.py, hub.py, backbone.py
Training code, the 3RScan data pipeline and evaluation stay in RelateAnything3D. Needs `relsgg` (RelateAnything).
"""
__all__ = ["RelateAnything3D", "RelationStage", "RelationsConfig", "load_config"]


def __getattr__(name):              # lazy: the CPU parts (cues, structure, graph) import without torch
    if name == "RelateAnything3D":
        from .infer import RelateAnything3D
        return RelateAnything3D
    if name in ("RelationStage", "RelationsConfig", "load_config"):
        from . import stage
        return getattr(stage, name)
    raise AttributeError(name)
