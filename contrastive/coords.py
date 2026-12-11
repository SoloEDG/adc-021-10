"""Orthogonal embedding-coordinate transforms and coordinate charts.

Coordinate convention (row vectors, matching the tower layout ``z = h @ w2``)::

    y_new = y_old @ Q,   Q.T @ Q = Q @ Q.T = I

Both towers share the *same* ``Q`` so their outputs live in one new coordinate
system.  For a projection matrix ``w2`` of shape ``(hidden, output)`` the
pushed-forward projection is ``w2_new = w2 @ Q``; feature gradients push forward
as ``g_new = g_old @ Q`` and pull back as ``g_old = g_new @ Q.T``.

Adam's element-wise second moment is not covariant under a *dense* mixing of
coordinates (only signed permutations are exact), so the migration layer keeps
the authoritative Adam state in the canonical training frame and carries the
coordinate chart as metadata; the coordinate-aware engine maps visible-frame
gradients back before the unchanged Adam update.  See ``migration.py``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

#: Absolute tolerance for "finite and verifiably orthogonal".  Generated
#: transforms agree to ~1e-15; a deliberately non-orthogonal matrix (random,
#: scaled, ...) fails by orders of magnitude.
ORTHOGONAL_ATOL = 1e-10


def as_float_matrix(q: Any, name: str = "Q") -> np.ndarray:
    """Convert *q* to a finite float64 2-D array."""
    arr = np.asarray(q, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D matrix, got ndim={arr.ndim}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def orthogonality_error(q: np.ndarray) -> float:
    """Max absolute violation of ``Q.T Q = I`` / ``Q Q.T = I``."""
    q = as_float_matrix(q)
    if q.shape[0] != q.shape[1]:
        return float("inf")
    eye = np.eye(q.shape[0], dtype=np.float64)
    err = max(
        float(np.max(np.abs(q.T @ q - eye))),
        float(np.max(np.abs(q @ q.T - eye))),
    )
    return err


def is_orthogonal(q: Any, atol: float = ORTHOGONAL_ATOL) -> bool:
    """True iff *q* is square, finite and orthogonal within *atol*."""
    try:
        return orthogonality_error(as_float_matrix(q)) <= atol
    except (ValueError, TypeError):
        return False


def check_orthogonal(q: Any, atol: float = ORTHOGONAL_ATOL, name: str = "Q") -> np.ndarray:
    """Validate *q* and return its float64 matrix; raise ``ValueError`` otherwise."""
    q = as_float_matrix(q, name)
    if q.shape[0] != q.shape[1]:
        raise ValueError(f"{name} must be square, got shape {q.shape}")
    err = orthogonality_error(q)
    if not np.isfinite(err) or err > atol:
        raise ValueError(
            f"{name} is not orthogonal: max |Q^TQ-I|/|QQ^T-I| = {err:.3e} "
            f"(tolerance {atol:g})"
        )
    return q


def matrix_sha256(q: np.ndarray) -> str:
    """Stable content hash of a float64 matrix (shape + raw bytes)."""
    q = np.asarray(q, dtype=np.float64)
    h = hashlib.sha256()
    h.update(repr(q.shape).encode())
    h.update(np.ascontiguousarray(q).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Transform fixtures / constructors used by tests, CLI and acceptance checks.
# ---------------------------------------------------------------------------

def signed_permutation(dim: int = 16, seed: Optional[int] = None,
                      rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """A random signed permutation matrix (exact orthogonal, monomial)."""
    if dim < 1:
        raise ValueError("dim must be positive")
    r = rng if rng is not None else np.random.default_rng(seed)
    q = np.zeros((dim, dim), dtype=np.float64)
    perm = r.permutation(dim)
    signs = r.choice(np.array([-1.0, 1.0]), size=dim)
    q[np.arange(dim), perm] = signs
    return q


def rotation_2d(dim: int = 16, i: int = 0, j: int = 1,
                angle: float = 0.7) -> np.ndarray:
    """Identity with a 2-D rotation block on coordinates (*i*, *j*)."""
    if dim < 2 or not (0 <= i < dim and 0 <= j < dim) or i == j:
        raise ValueError("need two distinct coordinate indices inside dim")
    q = np.eye(dim, dtype=np.float64)
    c, s = float(np.cos(angle)), float(np.sin(angle))
    q[i, i] = c
    q[i, j] = -s
    q[j, i] = s
    q[j, j] = c
    return q


def random_orthogonal(dim: int = 16, seed: Optional[int] = None,
                      rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Dense Haar-like orthogonal matrix via QR of a Gaussian matrix."""
    r = rng if rng is not None else np.random.default_rng(seed)
    q, _ = np.linalg.qr(r.normal(size=(dim, dim)))
    # Make the determinant +1 (a proper rotation) without changing orthogonality.
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def dense_orthogonal_with_rotation(dim: int = 16, seed: int = 129,
                                   angle: float = 0.7, i: int = 0,
                                   j: int = 1) -> np.ndarray:
    """A *dense* orthogonal transform that contains a 2-D rotation factor.

    Returns ``Q_dense @ R_ij(angle)`` where ``Q_dense`` is a random dense
    orthogonal matrix; the product is dense and still orthogonal, and the
    embedded planar rotation is an explicit factor of the coordinate change.
    """
    qr = random_orthogonal(dim, seed=seed)
    rot = rotation_2d(dim, i, j, angle)
    return qr @ rot


def transform_from_spec(spec: str, dim: Optional[int] = None) -> Tuple[str, np.ndarray, Dict[str, Any]]:
    """Parse a CLI/test transform specification like ``dense-rot:129:0.7``.

    Supported kinds: ``signed-perm[:seed]``, ``rotation[:i:j:angle]`` (dim via
    the *dim* argument or default 16), ``qr[:seed]`` and
    ``dense-rot[:seed:angle]``.
    """
    parts = spec.split(":")
    kind = parts[0]
    args = parts[1:]
    d = int(dim or 16)
    if kind in ("signed-perm", "signed_perm", "perm"):
        seed = int(args[0]) if args else None
        return kind, signed_permutation(d, seed=seed), {"seed": seed}
    if kind == "rotation":
        i = int(args[0]) if len(args) > 0 else 0
        j = int(args[1]) if len(args) > 1 else 1
        angle = float(args[2]) if len(args) > 2 else 0.7
        return kind, rotation_2d(d, i, j, angle), {"i": i, "j": j, "angle": angle}
    if kind in ("qr", "dense-qr", "random-orth"):
        seed = int(args[0]) if args else None
        return kind, random_orthogonal(d, seed=seed), {"seed": seed}
    if kind in ("dense-rot", "dense_rotation", "dense"):
        seed = int(args[0]) if args else 129
        angle = float(args[1]) if len(args) > 1 else 0.7
        i = int(args[2]) if len(args) > 2 else 0
        j = int(args[3]) if len(args) > 3 else 1
        return kind, dense_orthogonal_with_rotation(d, seed, angle, i, j), \
            {"seed": seed, "angle": angle, "i": i, "j": j}
    raise ValueError(f"unknown transform spec {spec!r}")


# ---------------------------------------------------------------------------
# Coordinate chart / versioned chain
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TransformRecord:
    """One migration step in a coordinate chain."""
    seq: int
    kind: str
    q_sha256: str
    q: np.ndarray = field(compare=False, repr=False)
    meta: Dict[str, Any] = field(default_factory=dict, compare=False)

    def to_payload(self) -> Dict[str, Any]:
        return {"seq": self.seq, "kind": self.kind, "q_sha256": self.q_sha256,
                "Q": self.q.tolist(), "meta": self.meta}

    @classmethod
    def from_payload(cls, data: Dict[str, Any], atol: float = ORTHOGONAL_ATOL) -> "TransformRecord":
        q = check_orthogonal(data["Q"], atol=atol, name=f"chain transform #{data.get('seq')}")
        if data.get("q_sha256") and data["q_sha256"] != matrix_sha256(q):
            raise ValueError("coordinate chain transform hash mismatch")
        return cls(seq=int(data["seq"]), kind=str(data.get("kind", "unknown")),
                    q_sha256=matrix_sha256(q), q=q, meta=dict(data.get("meta") or {}))


@dataclass
class CoordinateSpec:
    """Versioned coordinate chart for one training state.

    ``Q`` is the *composed* transform from the canonical training coordinates to
    the currently visible coordinates: ``y_visible = y_canonical @ Q``.  The
    chain records every migration in order, so two consecutive migrations
    compose as ``Q_total = Q1 @ Q2``.
    """
    dim: int
    Q: np.ndarray
    version: int = 0
    chain: Tuple[TransformRecord, ...] = ()

    def __post_init__(self) -> None:
        self.Q = check_orthogonal(self.Q, name="CoordinateSpec.Q")
        if self.Q.shape != (self.dim, self.dim):
            raise ValueError(f"coordinate dim {self.dim} != Q shape {self.Q.shape}")
        if self.version != len(self.chain):
            raise ValueError("coordinate version must equal chain length")

    @classmethod
    def identity(cls, dim: int) -> "CoordinateSpec":
        return cls(dim=dim, Q=np.eye(dim), version=0, chain=())

    @property
    def hash(self) -> str:
        return matrix_sha256(self.Q)

    def compose(self, next_q: np.ndarray, kind: str = "orthogonal",
                meta: Optional[Dict[str, Any]] = None,
                atol: float = ORTHOGONAL_ATOL) -> "CoordinateSpec":
        """Return the chart after applying *next_q* in the current visible frame."""
        next_q = check_orthogonal(next_q, atol=atol, name="migration Q")
        if next_q.shape != (self.dim, self.dim):
            raise ValueError(f"transform dim {next_q.shape[0]} does not match coordinate dim {self.dim}")
        total = self.Q @ next_q
        record = TransformRecord(seq=self.version + 1, kind=kind,
                                 q_sha256=matrix_sha256(next_q), q=next_q,
                                 meta=dict(meta or {}))
        return CoordinateSpec(dim=self.dim, Q=total, version=self.version + 1,
                              chain=self.chain + (record,))

    # -- row-vector coordinate maps ---------------------------------------
    def visible(self, rows: np.ndarray) -> np.ndarray:
        """Map canonical-frame rows/weights to visible coordinates: X @ Q."""
        return np.asarray(rows, dtype=np.float64) @ self.Q

    def canonical(self, rows_visible: np.ndarray) -> np.ndarray:
        """Map visible-frame rows/weights back to canonical: X @ Q.T."""
        return np.asarray(rows_visible, dtype=np.float64) @ self.Q.T

    def wire(self) -> Dict[str, Any]:
        """Small fencing envelope used inside one training session."""
        return {"version": self.version, "hash": self.hash, "dim": self.dim}

    def to_payload(self) -> Dict[str, Any]:
        return {"dim": self.dim, "version": self.version, "Q": self.Q.tolist(),
                "q_sha256": self.hash,
                "chain": [r.to_payload() for r in self.chain]}

    @classmethod
    def from_payload(cls, data: Dict[str, Any], atol: float = ORTHOGONAL_ATOL) -> "CoordinateSpec":
        if not isinstance(data, dict) or "Q" not in data:
            raise ValueError("invalid coordinate description")
        q = check_orthogonal(data["Q"], atol=atol, name="coordinate Q")
        dim = int(data.get("dim", q.shape[0]))
        if dim != q.shape[0]:
            raise ValueError("coordinate dim mismatch")
        chain = tuple(TransformRecord.from_payload(r, atol=atol) for r in data.get("chain", []))
        spec = cls(dim=dim, Q=q, version=int(data.get("version", len(chain))), chain=chain)
        if data.get("q_sha256") and data["q_sha256"] != spec.hash:
            raise ValueError("coordinate Q hash mismatch")
        # Re-derive the composed matrix from the chain and require agreement;
        # this catches a tampered top-level Q even when every record is valid.
        if chain:
            composed = np.eye(dim)
            for rec in chain:
                composed = composed @ rec.q
            if not np.allclose(composed, spec.Q, atol=1e-12, rtol=0):
                raise ValueError("coordinate chain composition does not match Q")
        return spec

    def describe(self) -> str:
        return json.dumps(self.to_payload(), sort_keys=True)
