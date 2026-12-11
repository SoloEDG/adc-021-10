"""CPU distributed paired contrastive training, NumPy float64."""

from .coords import (
    CoordinateSpec,
    TransformRecord,
    check_orthogonal,
    dense_orthogonal_with_rotation,
    is_orthogonal,
    orthogonality_error,
    random_orthogonal,
    rotation_2d,
    signed_permutation,
    transform_from_spec,
)
from .migration import CoordinateState, migrate_state
from .checkpoint import load, save, migrate_checkpoint

__all__ = [
    "CoordinateSpec",
    "TransformRecord",
    "CoordinateState",
    "migrate_state",
    "migrate_checkpoint",
    "check_orthogonal",
    "is_orthogonal",
    "orthogonality_error",
    "signed_permutation",
    "rotation_2d",
    "random_orthogonal",
    "dense_orthogonal_with_rotation",
    "transform_from_spec",
    "save",
    "load",
]
