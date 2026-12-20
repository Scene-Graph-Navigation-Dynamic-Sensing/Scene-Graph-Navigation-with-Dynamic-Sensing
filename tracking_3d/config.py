"""Every setting of the 3D tracker in one place.

The defaults are the configuration evaluated on the 8 ground-truth episodes (README.md, "Results"): mean IDF1 0.960,
142 identity switches. Each group below matches one stage of the tracker; see the module named in its docstring.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ShapeConfig:
    """Per-object voxel model (geometry/voxels.py, memory.py)."""
    max_cells: int = 512            # at most this many occupied voxels per object; cells grow with the object
    min_cell_m: float = 0.01        # smallest voxel: depth noise is ~1 cm, finer cells would only track noise
    min_fit_spacing_m: float = 0.02  # shape fits are measured in units of max(cell spacing, this)
    clean_views: bool = True        # add only a view's main point clusters (drops mask-edge strips on the background)


@dataclass
class LifecycleConfig:
    """Node states and existence (memory.py): tentative -> confirmed -> dormant."""
    confirm_hits: int = 2           # matches needed before a tentative node is confirmed
    r_init: float = 0.5             # existence of a new node
    r_hit: float = 0.35             # existence gained per match
    r_miss_factor: float = 0.6      # existence kept per miss (should be visible, not matched, not seen by presence check)
    r_dormant: float = 0.1          # below this: confirmed -> dormant, tentative -> deleted
    bank_size: int = 8              # appearance embeddings kept per node (DINO and SigLIP banks)
    seen_frames: int = 60           # frames remembered per node (two nodes matched in one frame are two objects)
    move_jump_m: float = 0.5        # a match whose centre jumped more than max(this, move_jump_rel x size) ...
    move_jump_rel: float = 0.75
    move_fit: float = 1.5           # ... and whose points do not fit the model: the object moved, restart its shape


@dataclass
class ScoreConfig:
    """Detection-to-node score (association/scoring.py)."""
    new_threshold: float = 0.3      # score of the "new object" option: a pair must beat it to match
    sig_weight: float = 0.5         # appearance = (1 - w) x DINO cosine + w x SigLIP cosine (best over the node's banks)
    gate_dist_m: float = 1.0        # "same place" pairs: centroids within this, or the view fits the node's shape ...
    gate_fit: float = 1.0           # ... with relative fit below this (big objects seen as a sliver)
    reloc_app: float = 0.8          # "relocated" pairs (dormant nodes only): appearance at least this,
    reloc_fit: float = 1.0          # aligned shape fit at most this,
    reloc_size: float = 1.0         # size difference (sum of |log extent ratio|) at most this


@dataclass
class RelocationConfig:
    """Second pass for detections left unmatched (association/relocation.py)."""
    enabled: bool = True
    app: float = 0.72               # appearance needed for a node whose old place is known to be empty
    fit: float = 1.5                # aligned shape fit at most this
    size: float = 1.5               # size difference at most this
    top: int = 8                    # candidates per detection, by appearance


@dataclass
class PresenceConfig:
    """Is an undetected node that should be visible still there? (association/presence.py)"""
    enabled: bool = True
    cos: float = 0.5                # pooled features inside its projected outline vs its reference
    on_surface: float = 0.5         # share of its visible voxels lying on the observed depth


@dataclass
class MergeConfig:
    """Track merging (merging.py)."""
    moved: bool = True              # an object moved while out of view: its new track is merged into the old identity
    moved_app: float = 0.6
    moved_fit: float = 1.0
    moved_size: float = 1.0
    moved_margin: float = 0.03      # the pair must beat both sides' next-best candidate by this much
    moved_retry_frames: int = 10    # every this many frames, every dormant node is compared again
    same_place: bool = True         # two active nodes on one object (a split): merged
    same_place_app: float = 0.8
    same_place_dist_m: float = 0.5  # centroids within max(this, same_place_dist_rel x size)
    same_place_dist_rel: float = 0.5
    same_place_size: float = 1.5
    same_place_fit: float = 1.5


@dataclass
class TrackerConfig:
    shape: ShapeConfig = field(default_factory=ShapeConfig)
    life: LifecycleConfig = field(default_factory=LifecycleConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    reloc: RelocationConfig = field(default_factory=RelocationConfig)
    presence: PresenceConfig = field(default_factory=PresenceConfig)
    merge: MergeConfig = field(default_factory=MergeConfig)
    device: str = "cuda"            # batched geometry (shape fit, alignment) on this device; "cpu" uses NumPy


@dataclass
class FeatureConfig:
    """Per-detection features (features/)."""
    dino: str = "~/Piumal/models/dinov3-vits16plus-pretrain-lvd1689m"   # DINOv3 ViT-S+/16 (Hugging Face format)
    dino_size: int = 672            # input resolution (square)
    siglip: str = "google/siglip-so400m-patch14-384"
    crop_context: float = 0.15      # SigLIP crop = box + this share of its size on each side
    quarter: int = 4                # masks and depth kept at 1/quarter resolution for the 2D cues
    dense_points: int = 256         # points per detection (farthest-point sampled from the lifted mask)
    min_mask_px: int = 300          # smaller masks are not tracked
    fmap_grid: int = 21             # pooled feature map per frame (presence check)
