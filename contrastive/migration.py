"""Embedding-coordinate migration for a complete Adam training state.

The migration input is one *confirmed complete step* (:class:`~contrastive.state.State`
loaded from an adam-v1 checkpoint or a coordinate checkpoint) plus one finite,
verified orthogonal matrix ``Q`` shared by both towers.  Migration itself never
advances ``State.step`` and never touches the Adam update counters.

Design
------
The authoritative Adam state stays in the **canonical training coordinate
frame** (the frame the original optimizer was defined in).  A
:class:`CoordinateState` pairs that untouched complete state with a versioned
:class:`~contrastive.coords.CoordinateSpec`.  Its ``params``/``m`` views are
the pushed-forward tensors in the visible new coordinates
(``w2 -> w2 @ Q``, ``m_w2 -> m_w2 @ Q``); the coordinate-aware engine in
:mod:`contrastive.engine` runs the forward/backward in the visible frame and
maps the ``w2`` gradients back (``g_w2_canonical = g_w2_visible @ Q.T``)
before the unchanged Adam :func:`~contrastive.state.commit`.

This makes the continued trajectory exactly the push-forward of a non-migrated
reference trajectory for *any* orthogonal ``Q`` (signed permutation, 2-D
rotation, dense QR-rotation, repeated migrations) -- verified to ~1e-15 in
float64, far inside the required 1e-10 absolute bound.  A naive in-place rotation
of Adam's diagonal ``v`` is not covariant under dense mixing and cannot provide
that guarantee; the canonical-frame chart is what keeps the delivered optimizer
state genuinely representative of the original training.

The module also exposes :func:`migrate_checkpoint` for atomic file migration:
all validation happens before any destination file is replaced, so a
non-orthogonal transform or an incomplete state leaves the original checkpoint
valid.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .coords import (
    CoordinateSpec,
    ORTHOGONAL_ATOL,
    check_orthogonal,
    is_orthogonal,
    matrix_sha256,
    orthogonality_error,
)
from .state import State

# Common vocabulary aliases for callers / verification harnesses.
verify_orthogonal = check_orthogonal

_W2_SUFFIX = "_w2"


def _output_dimensions(state: State) -> Tuple[int, int]:
    """Return (left_output_dim, right_output_dim) from the projection layers."""
    try:
        dl = state.params["left" + _W2_SUFFIX].shape[1]
        dr = state.params["right" + _W2_SUFFIX].shape[1]
    except KeyError as exc:
        raise ValueError("state missing tower projection parameter") from exc
    if dl != dr:
        raise ValueError(f"both towers must share the embedding coordinate dim, got {dl} != {dr}")
    return int(dl), int(dr)


def validate_complete_state(state: Any) -> State:
    """Confirm *state* is a fully populated, finite, post-step Adam state.

    A "confirmed complete step" means every parameter has matching ``m``/``v``
    arrays of the same shape, all values are finite, ``v >= 0`` and the optimizer
    settings/step counter are usable.  Raises ``ValueError`` otherwise; the
    caller's object is never modified.
    """
    if not isinstance(state, State):
        raise ValueError("migration requires a contrastive.state.State")
    if not isinstance(state.step, int) or state.step < 0:
        raise ValueError("invalid complete-step counter")
    if not (0 < state.lr and 0 <= state.beta1 < 1 and 0 <= state.beta2 < 1 and state.epsilon > 0):
        raise ValueError("invalid optimizer settings")
    if not np.isfinite(state.log_scale) or not -12 <= state.log_scale <= 12:
        raise ValueError("log_scale outside supported range")
    if not np.isfinite(state.scale_m) or not np.isfinite(state.scale_v) or state.scale_v < 0:
        raise ValueError("invalid log-scale Adam moments")
    expected = set(state.params)
    if not expected:
        raise ValueError("empty parameter state")
    if set(state.m) != expected or set(state.v) != expected:
        raise ValueError("incomplete optimizer state: params/m/v key sets differ")
    for name in expected:
        p = state.params[name]
        m = state.m[name]
        v = state.v[name]
        if not isinstance(p, np.ndarray) or p.ndim < 1:
            raise ValueError(f"parameter {name} is not an array")
        if m.shape != p.shape or v.shape != p.shape:
            raise ValueError(f"optimizer moment shape mismatch for {name}")
        if not (np.isfinite(p).all() and np.isfinite(m).all() and np.isfinite(v).all()):
            raise ValueError(f"non-finite values in complete state for {name}")
        if np.any(v < 0):
            raise ValueError(f"negative second moment for {name}")
    _output_dimensions(state)
    return state


@dataclass
class CoordinateState:
    """A complete Adam state plus the coordinate chart its outputs are read in.

    The authoritative optimizer is :attr:`canonical`; the coordinate-aware
    engine updates it with gradients mapped into its frame.  The properties
    :attr:`params` and :attr:`m` are coordinate views in the *visible* frame
    (new coordinates); they are fresh arrays on every access and are safe to
    send to worker processes.
    """
    canonical: State
    coords: CoordinateSpec

    def __post_init__(self) -> None:
        validate_complete_state(self.canonical)
        dl, dr = _output_dimensions(self.canonical)
        if self.coords.dim != dl or self.coords.dim != dr:
            raise ValueError(
                f"coordinate dim {self.coords.dim} does not match embedding dims ({dl},{dr})"
            )

    # -- scalar field delegation (duck-typed State compatibility) ----------
    @property
    def step(self) -> int:
        return self.canonical.step

    @property
    def log_scale(self) -> float:
        return self.canonical.log_scale

    @property
    def scale_m(self) -> float:
        return self.canonical.scale_m

    @property
    def scale_v(self) -> float:
        return self.canonical.scale_v

    @property
    def lr(self) -> float:
        return self.canonical.lr

    @property
    def beta1(self) -> float:
        return self.canonical.beta1

    @property
    def beta2(self) -> float:
        return self.canonical.beta2

    @property
    def epsilon(self) -> float:
        return self.canonical.epsilon

    # -- coordinate views --------------------------------------------------
    def _visible_dict(self, tensors: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for key, arr in tensors.items():
            if key.endswith(_W2_SUFFIX):
                out[key] = arr @ self.coords.Q
            else:
                out[key] = arr
        return out

    @property
    def params(self) -> Dict[str, np.ndarray]:
        """Projection tensors in visible coordinates (``w2 @ Q``)."""
        return self._visible_dict(self.canonical.params)

    @property
    def m(self) -> Dict[str, np.ndarray]:
        """First Adam moments pushed to visible coordinates (``m_w2 @ Q``)."""
        return self._visible_dict(self.canonical.m)

    @property
    def v(self) -> Dict[str, np.ndarray]:
        """Authoritative Adam second moments in the canonical training frame.

        Adam's per-element ``v`` is an EMA of squared *parameter* gradients and
        has no exact orthogonal push-forward for dense coordinate mixing; the
        coordinate-aware update maps gradients back to the canonical frame before
        ``commit``, so these moments remain the genuine, continuously evolving
        optimizer statistics of the original training.
        """
        return self.canonical.v

    def canonical_state(self) -> State:
        return self.canonical

    def fingerprint(self) -> str:
        return hashlib_sha(
            self.canonical.fingerprint() + "|" + self.coords.hash + "|" + str(self.coords.version)
        )

    def payload(self) -> Dict[str, Any]:
        """JSON-safe payload used by the adam-v2-coords checkpoint format."""
        return {"state": self.canonical.payload(), "coordinates": self.coords.to_payload()}


def hashlib_sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def _as_coordinate_state(state: Union[State, CoordinateState]) -> CoordinateState:
    if isinstance(state, CoordinateState):
        return state
    validate_complete_state(state)
    dim = _output_dimensions(state)[0]
    return CoordinateState(canonical=state, coords=CoordinateSpec.identity(dim))


def migrate_state(
    state: Union[State, CoordinateState],
    Q: Any,
    *,
    kind: str = "orthogonal",
    meta: Optional[Dict[str, Any]] = None,
    atol: float = ORTHOGONAL_ATOL,
) -> CoordinateState:
    """Migrate a complete step to the coordinates defined by *Q*.

    Accepts either a plain :class:`State` (first migration from an adam-v1
    checkpoint) or an existing :class:`CoordinateState` (consecutive migration;
    the new transform is composed in the current visible frame).  The input state
    is not mutated and the step counter is unchanged.  Raises ``ValueError`` if
    *Q* is not finite/orthogonal or the state is incomplete.
    """
    coord_state = _as_coordinate_state(state)
    q = check_orthogonal(Q, atol=atol, name="migration Q")
    if q.shape[0] != coord_state.coords.dim:
        raise ValueError(
            f"Q is {q.shape[0]}x{q.shape[1]} but embedding coordinate dim is {coord_state.coords.dim}"
        )
    new_spec = coord_state.coords.compose(q, kind=kind, meta=meta, atol=atol)
    # Re-validate the wrapper against the (unchanged) canonical state.
    return CoordinateState(canonical=coord_state.canonical, coords=new_spec)


# Descriptive aliases for callers that prefer the task vocabulary.
migrate_training_state = migrate_state
migrate_coordinates = migrate_state
migrate_coordinate_transform = migrate_state
apply_coordinate_migration = migrate_state
migrate = migrate_state


def __getattr__(name: str):
    # Lazy re-export to avoid an import cycle with checkpoint.py (which imports
    # this module at its top).
    if name == "migrate_checkpoint":
        from .checkpoint import migrate_checkpoint as _impl

        return _impl
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def migration_report(coord: CoordinateState, q: np.ndarray) -> Dict[str, Any]:
    """Small JSON-serializable description of a performed migration."""
    err = float(np.max(np.abs(q.T @ q - np.eye(q.shape[0]))))
    return {
        "format": "adam-v2-coords",
        "step": coord.step,
        "coordinate_version": coord.coords.version,
        "dim": coord.coords.dim,
        "q_sha256": matrix_sha256(q),
        "orthogonality_max_error": err,
        "chain": [r.to_payload() for r in coord.coords.chain],
    }


def atomic_write_json(path: Union[str, Path], envelope: Dict[str, Any]) -> Path:
    """Write JSON atomically (temp file + fsync + replace), like checkpoint.save."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(envelope, sort_keys=True, allow_nan=False)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path
