"""Command-line entry for embedding-coordinate checkpoint migration.

Examples
--------
python -m contrastive.migrate_cli --input ckpt.json --output new.json \
    --transform dense-rot:129:0.7
python -m contrastive.migrate_cli --input ckpt.json --output new.json \
    --q-file Q.json
python -m contrastive.migrate_cli --input ckpt.json --transform signed-perm:129
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .checkpoint import load, migrate_checkpoint
from .coords import transform_from_spec


def _load_q_file(path):
    x = json.loads(Path(path).read_text())
    if isinstance(x, dict):
        q = x.get("Q", x.get("matrix"))
    else:
        q = x
    return np.asarray(q, dtype=np.float64)


def main(argv=None):
    p = argparse.ArgumentParser(description="Migrate a complete Adam checkpoint to a new orthogonal embedding coordinate")
    p.add_argument("--input", "-i", required=True, help="source checkpoint (adam-v1 or adam-v2-coords)")
    p.add_argument("--output", "-o", default=None, help="destination checkpoint (default: atomic in-place replace)")
    p.add_argument("--transform", help="built-in spec: signed-perm[:seed] | rotation[:i:j:angle] | qr[:seed] | dense-rot[:seed:angle]")
    p.add_argument("--q-file", help="JSON file with a 2-D Q matrix (or {'Q':[...]})")
    p.add_argument("--atol", type=float, default=1e-10, help="orthogonality absolute tolerance")
    args = p.parse_args(argv)

    if bool(args.transform) == bool(args.q_file):
        p.error("provide exactly one of --transform or --q-file")

    loaded = load(args.input)
    dim = loaded.coords.dim if hasattr(loaded, "coords") else loaded.params["left_w2"].shape[1]
    if args.q_file:
        Q = _load_q_file(args.q_file)
        kind, meta = "q-file", {"source": str(args.q_file)}
    else:
        kind, Q, meta = transform_from_spec(args.transform, dim=dim)
    migrated, target = migrate_checkpoint(args.input, Q, args.output, kind=kind, meta=meta, atol=args.atol)
    report = {
        "output": str(target),
        "format": "adam-v2-coords",
        "step": migrated.step,
        "coordinate_version": migrated.coords.version,
        "dim": migrated.coords.dim,
        "chain": [r.to_payload() for r in migrated.coords.chain],
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
