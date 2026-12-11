"""Standalone acceptance report for embedding-coordinate migration.

Runs the exact public workload from the task specification:
seed 129, 512 pairs, hidden 64, embedding 16, three real processes.
Scenarios: signed permutation, dense orthogonal with a 2-D rotation, and two
consecutive migrations (with a training step between them).

Checks the 1e-10 absolute contract:
  * migration-time similarity / both directional objectives / raw-input grads;
  * parameters and per-step gradients after three continued Adam steps against
    the non-migrated reference converted to the new coordinates per step.

Run: python3 benchmarks/migration_acceptance.py
Exit code is non-zero if any bound is violated.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from contrastive.pairs import synthetic
from contrastive.state import State
from contrastive.engine import Trainer, reference
from contrastive.towers import encode, input_gradient
from contrastive.objective import anchor_loss, directional_losses
from contrastive.migration import migrate_state
from contrastive.coords import (
    signed_permutation,
    dense_orthogonal_with_rotation,
    check_orthogonal,
)

SEED = 129
N = 512
LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED = 8, 6, 64, 16
WORLD = 3
STEPS = 3
ATOL = 1e-10
COUNTS = [171, 171, 170]


def invariance(ck, q, data):
    coord = migrate_state(ck, q, kind="acceptance")
    xl = np.asarray([p.left for p in data], dtype=np.float64).reshape(N, LEFT_DIM)
    xr = np.asarray([p.right for p in data], dtype=np.float64).reshape(N, RIGHT_DIM)
    idx = np.arange(N)
    a0, cL0 = encode(xl, ck.params, "left")
    b0, cR0 = encode(xr, ck.params, "right")
    l2r0, r2l0, c0 = directional_losses(a0, b0, idx, ck.log_scale)
    _, ga0, gb0, _ = anchor_loss(a0, b0, idx, ck.log_scale)
    dxL0 = input_gradient(ga0, cL0, ck.params, "left")
    dxR0 = input_gradient(gb0, cR0, ck.params, "right")
    pv = coord.params
    a1, cL1 = encode(xl, pv, "left")
    b1, cR1 = encode(xr, pv, "right")
    l2r1, r2l1, c1 = directional_losses(a1, b1, idx, ck.log_scale)
    _, ga1, gb1, _ = anchor_loss(a1, b1, idx, ck.log_scale)
    dxL1 = input_gradient(ga1, cL1, pv, "left")
    dxR1 = input_gradient(gb1, cR1, pv, "right")
    return {
        "similarity_matrix_max_abs": float(np.max(np.abs(a0 @ b0.T - a1 @ b1.T))),
        "objective_l2r_abs": abs(l2r0 - l2r1),
        "objective_r2l_abs": abs(r2l0 - r2l1),
        "objective_combined_abs": abs(c0 - c1),
        "input_gradient_left_max_abs": float(np.max(np.abs(dxL0 - dxL1))),
        "input_gradient_right_max_abs": float(np.max(np.abs(dxR0 - dxR1))),
        "output_coordinate_push_max_abs": float(max(
            np.max(np.abs(a1 - a0 @ q)), np.max(np.abs(b1 - b0 @ q)))),
    }, coord


def reference_chain(ck, data, steps):
    states, grads = [], []
    cur = ck
    for _ in range(steps):
        cur, rep = reference(cur, data)
        states.append(cur)
        grads.append(rep["gradients"])
    return states, grads


def run_scenario(name, q, ck, data, trainer, double=False):
    t0 = time.perf_counter()
    inv, coord0 = invariance(ck, q, data)
    if double:
        # q here is Q1; apply Q2 after one real step, compose expectations.
        q1 = q
        q2 = dense_orthogonal_with_rotation(EMBED, seed=202, angle=0.91)
        q_total = q1 @ q2
        cs1, rep1 = trainer.step(coord0, data, counts=COUNTS)
        assert rep1["coord_version"] == 1
        coord = migrate_state(cs1, q2, kind="dense-rot")
        oracle_states, oracle_grads = reference_chain(ck, data, STEPS + 1)
        compare_idx = range(1, STEPS + 1)  # Q2 steps map to oracle steps 2..4
        qref = q_total
    else:
        coord = coord0
        oracle_states, oracle_grads = reference_chain(ck, data, STEPS)
        compare_idx = range(STEPS)
        qref = q
    worst_p = worst_g = 0.0
    per_step = []
    for k, oi in enumerate(compare_idx):
        coord, rep = trainer.step(coord, data, counts=COUNTS)
        ps = gs_ = 0.0
        for key in coord.canonical.params:
            if key.endswith("_w2"):
                ep = oracle_states[oi].params[key] @ qref
                eg = oracle_grads[oi][key] @ qref
            else:
                ep = oracle_states[oi].params[key]
                eg = oracle_grads[oi][key]
            ps = max(ps, float(np.max(np.abs(coord.params[key] - ep))))
            gs_ = max(gs_, float(np.max(np.abs(rep["gradients"][key] - eg))))
        worst_p = max(worst_p, ps)
        worst_g = max(worst_g, gs_)
        per_step.append({"step_after_migration": k + 1, "param_max_abs": ps, "gradient_max_abs": gs_})
    elapsed = time.perf_counter() - t0
    ok = all(v <= ATOL for v in inv.values()) and worst_p <= ATOL and worst_g <= ATOL
    return {
        "scenario": name,
        "orthogonality_error": float(orth_err(q if not double else q_total)),
        "invariance": inv,
        "three_step": per_step,
        "worst_parameter_abs": worst_p,
        "worst_gradient_abs": worst_g,
        "elapsed_seconds": elapsed,
        "passed_1e-10": bool(ok),
    }


def orth_err(q):
    return np.max(np.abs(q.T @ q - np.eye(EMBED)))


def main():
    data = synthetic(N, LEFT_DIM, RIGHT_DIM, seed=SEED)
    fresh = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=SEED)
    check_orthogonal(signed_permutation(EMBED, seed=SEED))
    check_orthogonal(dense_orthogonal_with_rotation(EMBED, seed=SEED + 7, angle=0.73))
    with Trainer(WORLD, timeout=60.0) as trainer:
        ck, first = trainer.step(fresh, data, counts=COUNTS)
        assert len(set(first["worker_pids"])) == WORLD
        q_signed = signed_permutation(EMBED, seed=SEED)
        q_dense = dense_orthogonal_with_rotation(EMBED, seed=SEED + 7, angle=0.73)
        report = {
            "config": {"seed": SEED, "pairs": N, "hidden": HIDDEN, "embedding": EMBED,
                      "processes": WORLD, "post_steps": STEPS, "atol": ATOL, "counts": COUNTS},
            "complete_step_loss": first["loss"],
            "scenarios": [
                run_scenario("signed_permutation", q_signed, ck, data, trainer),
                run_scenario("dense_orthogonal_with_2d_rotation", q_dense, ck, data, trainer),
                run_scenario("two_consecutive_migrations", q_signed, ck, data, trainer, double=True),
            ],
        }
    print(json.dumps(report, indent=2, allow_nan=False))
    if not all(s["passed_1e-10"] for s in report["scenarios"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
