"""Acceptance tests for embedding-coordinate migration (adc-021 feature).

Fixed public workload from the task specification:
seed 129, 512 paired occurrences, hidden 64, embedding/output coordinate 16,
three real worker processes (``Trainer(world=3)``).

Covered transforms:
  * signed permutation (exact Adam-coordinate covariance);
  * a dense orthogonal transform containing a 2-D rotation factor;
  * two consecutive migrations (chain composition Q1 @ Q2, including a training
    step between the two migrations).

Numerical contract (absolute tolerance 1e-10):
  * migration-time similarity matrices, both directional objectives and raw
    input derivatives are unchanged;
  * after three continued Adam steps, visible parameters and per-step parameter
    gradients correspond to the non-migrated reference trajectory converted to
    the new coordinates after every completed step;
  * invalid Q / incomplete state never invalidates the original checkpoint;
  * migration peak traced memory stays within the reference of keeping two full
    training states;
  * one training step sees exactly one coordinate version across all processes.
"""
import copy
import contextlib
import io
import json
import os
import tempfile
import tracemalloc
import unittest
from pathlib import Path

import numpy as np

from contrastive.pairs import synthetic
from contrastive.state import State
from contrastive.engine import Trainer, reference, check_feature_versions
from contrastive.towers import encode, input_gradient
from contrastive.objective import anchor_loss, directional_losses
from contrastive.migration import CoordinateState, migrate_state, validate_complete_state
from contrastive.coords import (
    CoordinateSpec,
    dense_orthogonal_with_rotation,
    is_orthogonal,
    rotation_2d,
    signed_permutation,
    check_orthogonal,
)
from contrastive.checkpoint import save, load, migrate_checkpoint
from contrastive.migrate_cli import main as cli_main

SEED = 129
N_PAIRS = 512
LEFT_DIM = 8
RIGHT_DIM = 6
HIDDEN = 64
EMBED = 16
WORLD = 3
POST_STEPS = 3
ATOL = 1e-10
COUNTS = [171, 171, 170]  # balanced(512, 3)


def make_data():
    return synthetic(N_PAIRS, LEFT_DIM, RIGHT_DIM, seed=SEED)


def make_fresh_state():
    return State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBED, seed=SEED)


def q_signed():
    return signed_permutation(EMBED, seed=SEED)


def q_dense_rotation():
    # Dense random orthogonal times an explicit 2-D rotation block.
    return dense_orthogonal_with_rotation(EMBED, seed=SEED + 7, angle=0.73, i=0, j=1)


def stack_inputs(data):
    xl = np.asarray([p.left for p in data], dtype=np.float64).reshape(len(data), LEFT_DIM)
    xr = np.asarray([p.right for p in data], dtype=np.float64).reshape(len(data), RIGHT_DIM)
    return xl, xr


def invariance_errors(ck, q, data):
    """Before/after migration equivalence at the migration boundary."""
    coord = migrate_state(ck, q, kind="test-q")
    pv = coord.params
    xl, xr = stack_inputs(data)
    idx = np.arange(len(data))

    a0, cL0 = encode(xl, ck.params, "left")
    b0, cR0 = encode(xr, ck.params, "right")
    l2r0, r2l0, comb0 = directional_losses(a0, b0, idx, ck.log_scale)
    loss0, ga0, gb0, _ = anchor_loss(a0, b0, idx, ck.log_scale)
    dxL0 = input_gradient(ga0, cL0, ck.params, "left")
    dxR0 = input_gradient(gb0, cR0, ck.params, "right")
    sim0 = a0 @ b0.T

    a1, cL1 = encode(xl, pv, "left")
    b1, cR1 = encode(xr, pv, "right")
    l2r1, r2l1, comb1 = directional_losses(a1, b1, idx, ck.log_scale)
    loss1, ga1, gb1, _ = anchor_loss(a1, b1, idx, ck.log_scale)
    dxL1 = input_gradient(ga1, cL1, pv, "left")
    dxR1 = input_gradient(gb1, cR1, pv, "right")
    sim1 = a1 @ b1.T

    errs = {
        "similarity_matrix": float(np.max(np.abs(sim0 - sim1))),
        "outputs_left_vs_Q": float(np.max(np.abs(a1 - a0 @ q))),
        "outputs_right_vs_Q": float(np.max(np.abs(b1 - b0 @ q))),
        "objective_left_to_right": abs(l2r0 - l2r1),
        "objective_right_to_left": abs(r2l0 - r2l1),
        "objective_combined": abs(comb0 - comb1),
        "anchor_loss_total": abs(loss0 - loss1),
        "input_gradient_left": float(np.max(np.abs(dxL0 - dxL1))),
        "input_gradient_right": float(np.max(np.abs(dxR0 - dxR1))),
        "feature_grad_left_vs_Q": float(np.max(np.abs(ga1 - ga0 @ q))),
        "feature_grad_right_vs_Q": float(np.max(np.abs(gb1 - gb0 @ q))),
    }
    return errs, coord


def reference_chain(ck, data, steps):
    states, reports = [], []
    cur = ck
    for _ in range(steps):
        cur, rep = reference(cur, data)
        states.append(cur)
        reports.append(rep)
    return states, reports


def compare_coordinate_trajectory(test, coord0, q_expected, oracle_states, oracle_reports,
                                  trainer, data, steps=POST_STEPS, counts=COUNTS):
    """Run *steps* distributed coordinate steps and compare to Q-converted oracle."""
    coord = coord0
    worst_param = 0.0
    worst_grad = 0.0
    for k in range(steps):
        coord, rep = trainer.step(coord, data, counts=counts)
        test.assertIsInstance(coord, CoordinateState)
        test.assertEqual(rep["coord_version"], coord.coords.version)
        test.assertEqual(len(set(rep["worker_pids"])), WORLD)
        test.assertNotIn(os.getpid(), rep["worker_pids"])
        exp_state = oracle_states[k]
        exp_rep = oracle_reports[k]
        for key in coord.canonical.params:
            got_p = coord.params[key]
            if key.endswith("_w2"):
                exp_p = exp_state.params[key] @ q_expected
                exp_g = exp_rep["gradients"][key] @ q_expected
            else:
                exp_p = exp_state.params[key]
                exp_g = exp_rep["gradients"][key]
            perr = float(np.max(np.abs(got_p - exp_p)))
            gerr = float(np.max(np.abs(rep["gradients"][key] - exp_g)))
            worst_param = max(worst_param, perr)
            worst_grad = max(worst_grad, gerr)
            test.assertLessEqual(perr, ATOL, f"parameter {key} step {k+1} err {perr:.3e}")
            test.assertLessEqual(gerr, ATOL, f"gradient {key} step {k+1} err {gerr:.3e}")
    return worst_param, worst_grad, coord


class MigrationAcceptance(unittest.TestCase):
    data = None
    workdir = None
    ck_path = None
    ck_fingerprint = None

    @classmethod
    def setUpClass(cls):
        cls.data = make_data()
        cls.workdir = tempfile.TemporaryDirectory()
        cls.ck_path = Path(cls.workdir.name) / "complete_step1.json"
        # One confirmed complete step produced by the real three-process engine.
        fresh = make_fresh_state()
        with Trainer(WORLD, timeout=60.0) as tr:
            ck_dist, report = tr.step(fresh, cls.data, counts=COUNTS)
            assert report["loss"] > 0.0
        save(cls.ck_path, ck_dist)
        reloaded = load(cls.ck_path)
        assert reloaded.fingerprint() == ck_dist.fingerprint()
        cls.ck_fingerprint = ck_dist.fingerprint()

    @classmethod
    def tearDownClass(cls):
        cls.workdir.cleanup()

    def load_ck(self):
        ck = load(self.ck_path)
        self.assertIsInstance(ck, State)
        self.assertEqual(ck.step, 1)
        return ck

    # -- transform verification ------------------------------------------
    def test_orthogonal_transforms_are_verifiable(self):
        for q in (q_signed(), rotation_2d(EMBED, 0, 1, 0.7), q_dense_rotation(),
                  CoordinateSpec.identity(EMBED).Q):
            err = float(np.max(np.abs(q.T @ q - np.eye(EMBED))))
            self.assertLess(err, 1e-12)
            check_orthogonal(q)  # raises if not orthogonal
            self.assertTrue(is_orthogonal(q))
        bad = [
            np.random.default_rng(0).normal(size=(EMBED, EMBED)),       # dense random
            2.0 * np.eye(EMBED),                                        # scaled
            np.ones((EMBED, EMBED)),                                   # rank one
            np.eye(EMBED) * np.nan,                                     # non-finite
            np.zeros((EMBED, EMBED - 1)),                               # rectangular
        ]
        for q in bad:
            self.assertFalse(is_orthogonal(q, atol=1e-10))
            with self.assertRaises(ValueError):
                migrate_state(self.load_ck(), q)

    # -- migration-time invariance, both Q families ------------------------
    def test_invariance_signed_permutation(self):
        ck = self.load_ck()
        errs, coord = invariance_errors(ck, q_signed(), self.data)
        for name, value in errs.items():
            self.assertLessEqual(value, ATOL, f"signed invariance {name}={value:.3e}")
        self.assertEqual(coord.step, ck.step)  # migration consumes no step
        self.assertEqual(ck.fingerprint(), self.ck_fingerprint)  # input untouched
        np.testing.assert_allclose(coord.params["left_w2"], ck.params["left_w2"] @ q_signed(), atol=1e-12)
        print("\n[signed invariance max err]", max(errs.values()))

    def test_invariance_dense_rotation_and_input_derivatives(self):
        ck = self.load_ck()
        q = q_dense_rotation()
        errs, coord = invariance_errors(ck, q, self.data)
        for name, value in errs.items():
            self.assertLessEqual(value, ATOL, f"dense invariance {name}={value:.3e}")
        self.assertEqual(coord.coords.version, 1)
        self.assertEqual(coord.step, ck.step)
        print("\n[dense invariance max err]", max(errs.values()),
              {k: f"{v:.2e}" for k, v in errs.items()})

    # -- three continued steps vs converted non-migrated reference --------
    def test_signed_permutation_three_steps_three_processes(self):
        ck = self.load_ck()
        q = q_signed()
        coord0 = migrate_state(ck, q, kind="signed-perm", meta={"seed": SEED})
        oracle_states, oracle_reports = reference_chain(self.load_ck(), self.data, POST_STEPS)
        with Trainer(WORLD, timeout=60.0) as tr:
            wp, wg, final = compare_coordinate_trajectory(
                self, coord0, q, oracle_states, oracle_reports, tr, self.data)
        self.assertLessEqual(wp, ATOL)
        self.assertLessEqual(wg, ATOL)
        # The migrated state is a complete restorable v2 checkpoint.
        path = Path(self.workdir.name) / "signed_migrated.json"
        save(path, final)
        restored = load(path)
        self.assertIsInstance(restored, CoordinateState)
        self.assertEqual(restored.fingerprint(), final.fingerprint())
        np.testing.assert_allclose(restored.coords.Q, q, atol=1e-14)
        with Trainer(WORLD, timeout=60.0) as tr:
            extra, rep = tr.step(restored, self.data, counts=COUNTS)
        self.assertEqual(extra.step, ck.step + POST_STEPS + 1)
        self.assertEqual(rep["coord_version"], 1)
        print(f"\n[signed 3-step] worst param err={wp:.3e} grad err={wg:.3e}")

    def test_dense_rotation_three_steps_three_processes(self):
        ck = self.load_ck()
        q = q_dense_rotation()
        # File-level migration + reload exercises the delivered checkpoint path.
        migrated_path = Path(self.workdir.name) / "dense_migrated.json"
        migrated, target = migrate_checkpoint(self.ck_path, q, migrated_path,
                                              kind="dense-rot", meta={"seed": SEED + 7, "angle": 0.73})
        self.assertEqual(str(target), str(migrated_path))
        coord0 = load(migrated_path)
        self.assertIsInstance(coord0, CoordinateState)
        np.testing.assert_allclose(coord0.coords.Q, q, atol=1e-14)
        oracle_states, oracle_reports = reference_chain(self.load_ck(), self.data, POST_STEPS)
        with Trainer(WORLD, timeout=60.0) as tr:
            wp, wg, final = compare_coordinate_trajectory(
                self, coord0, q, oracle_states, oracle_reports, tr, self.data)
        self.assertLessEqual(wp, ATOL)
        self.assertLessEqual(wg, ATOL)
        # Re-save the continued state and restore again (re-restore capability).
        again = Path(self.workdir.name) / "dense_continued.json"
        save(again, final)
        reloaded = load(again)
        self.assertEqual(reloaded.step, ck.step + POST_STEPS)
        self.assertEqual(reloaded.coords.version, 1)
        np.testing.assert_allclose(reloaded.coords.Q, q, atol=1e-14)
        print(f"\n[dense 3-step] worst param err={wp:.3e} grad err={wg:.3e}")

    # -- two consecutive migrations ---------------------------------------
    def test_two_consecutive_migrations_with_step_between(self):
        ck = self.load_ck()
        q1 = signed_permutation(EMBED, seed=101)
        q2 = dense_orthogonal_with_rotation(EMBED, seed=202, angle=0.91)
        q_total = q1 @ q2
        # First migration, then one real training step in Q1 coordinates.
        cs1 = migrate_state(ck, q1, kind="signed-perm", meta={"seed": 101})
        with Trainer(WORLD, timeout=60.0) as tr:
            cs1b, rep1 = tr.step(cs1, self.data, counts=COUNTS)
            self.assertEqual(rep1["coord_version"], 1)
            self.assertEqual(cs1b.step, ck.step + 1)
            # Second migration happens between steps; no step is consumed.
            cs2 = migrate_state(cs1b, q2, kind="dense-rot", meta={"seed": 202, "angle": 0.91})
            self.assertEqual(cs2.step, ck.step + 1)
            self.assertEqual(cs2.coords.version, 2)
            np.testing.assert_allclose(cs2.coords.Q, q_total, atol=1e-14)
            # Oracle: four old-coordinate reference steps from the original ck;
            # the three Q2 steps correspond to oracle steps 2..4.
            oracle_states, oracle_reports = reference_chain(self.load_ck(), self.data, 4)
            worst_param = worst_grad = 0.0
            cur = cs2
            for k in range(3):
                cur, rep = tr.step(cur, self.data, counts=COUNTS)
                exp_state = oracle_states[k + 1]
                exp_rep = oracle_reports[k + 1]
                self.assertEqual(rep["coord_version"], 2)
                for key in cur.canonical.params:
                    if key.endswith("_w2"):
                        exp_p = exp_state.params[key] @ q_total
                        exp_g = exp_rep["gradients"][key] @ q_total
                    else:
                        exp_p = exp_state.params[key]
                        exp_g = exp_rep["gradients"][key]
                    perr = float(np.max(np.abs(cur.params[key] - exp_p)))
                    gerr = float(np.max(np.abs(rep["gradients"][key] - exp_g)))
                    worst_param = max(worst_param, perr)
                    worst_grad = max(worst_grad, gerr)
                    self.assertLessEqual(perr, ATOL, f"double param {key} k={k} {perr:.3e}")
                    self.assertLessEqual(gerr, ATOL, f"double grad {key} k={k} {gerr:.3e}")
            self.assertEqual(cur.step, ck.step + 4)
        # Chain checkpoint carries both records and recomposes to Q1@Q2.
        path = Path(self.workdir.name) / "double.json"
        save(path, cur)
        restored = load(path)
        self.assertEqual(len(restored.coords.chain), 2)
        np.testing.assert_allclose(restored.coords.Q, q_total, atol=1e-14)
        print(f"\n[double migration] worst param err={worst_param:.3e} grad err={worst_grad:.3e}")

    # -- failure atomicity --------------------------------------------------
    def test_invalid_q_keeps_original_checkpoint_valid(self):
        bad = np.random.default_rng(3).normal(size=(EMBED, EMBED))
        dst = Path(self.workdir.name) / "must_not_exist.json"
        with self.assertRaises(ValueError):
            migrate_checkpoint(self.ck_path, bad, dst)
        self.assertFalse(dst.exists())
        # In-place failed migration must leave the original file byte-identical.
        inplace = Path(self.workdir.name) / "inplace.json"
        inplace.write_bytes(Path(self.ck_path).read_bytes())
        before = inplace.read_bytes()
        with self.assertRaises(ValueError):
            migrate_checkpoint(inplace, bad)
        self.assertEqual(inplace.read_bytes(), before)
        still = load(inplace)
        self.assertEqual(still.fingerprint(), self.ck_fingerprint)
        # Non-orthogonal Q rejected by the state-level entry too.
        with self.assertRaises(ValueError):
            migrate_state(self.load_ck(), 3.0 * np.eye(EMBED))

    def test_incomplete_state_and_corrupt_checkpoint_rejected(self):
        ck = self.load_ck()
        broken = State(params=dict(ck.params), m={}, v=dict(ck.v), step=ck.step)
        with self.assertRaises(ValueError):
            validate_complete_state(broken)
        with self.assertRaises(ValueError):
            migrate_state(broken, q_signed())
        # A checkpoint whose state block is missing moment arrays is corrupt and
        # migration must not write a destination.
        corrupt = Path(self.workdir.name) / "corrupt.json"
        envelope = json.loads(Path(self.ck_path).read_text())
        del envelope["state"]["m"]
        corrupt.write_text(json.dumps(envelope))
        dst = Path(self.workdir.name) / "from_corrupt.json"
        with self.assertRaises(ValueError):
            migrate_checkpoint(corrupt, q_signed(), dst)
        self.assertFalse(dst.exists())

    def test_failed_coordinate_step_publishes_nothing_and_fence_guards(self):
        q = q_signed()
        cs = migrate_state(self.load_ck(), q)
        before_fp = cs.canonical.fingerprint()
        # Version fencing unit guard.
        feats = [(np.zeros((1, EMBED)), np.zeros((1, EMBED)), 111, 1),
                 (np.zeros((1, EMBED)), np.zeros((1, EMBED)), 222, 1)]
        self.assertEqual(check_feature_versions(feats, 1), [1, 1])
        with self.assertRaises(RuntimeError):
            check_feature_versions(feats[:1] + [(feats[1][0], feats[1][1], 222, 0)], 1)
        with Trainer(WORLD, timeout=60.0) as tr:
            with self.assertRaises(RuntimeError):
                tr.step(cs, self.data, counts=COUNTS, crash_rank=1)
            # No commit happened: the migrated state still represents step 1.
            self.assertEqual(cs.canonical.fingerprint(), before_fp)
            self.assertEqual(cs.step, 1)
            # The engine recovers and a clean coordinate step succeeds under v1.
            recovered, rep = tr.step(cs, self.data, counts=COUNTS)
            self.assertEqual(recovered.step, 2)
            self.assertEqual(rep["coord_version"], 1)
            self.assertEqual(rep["worker_coord_versions"], [1, 1, 1])

    # -- memory envelope ----------------------------------------------------
    def test_migration_peak_within_two_full_states(self):
        ck = self.load_ck()
        q = q_dense_rotation()
        one_state_bytes = sum(a.nbytes for group in (ck.params, ck.m, ck.v) for a in group.values())
        tracemalloc.start()
        try:
            coord = migrate_state(ck, q)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # The reference envelope is simultaneously keeping pre + post complete
        # training states (two copies of params+m+v).  Our chart migration only
        # adds a 16x16 Q and chain metadata and never duplicates the Adam state.
        two_full_states = 2 * one_state_bytes
        self.assertLess(peak, two_full_states,
                        f"migration peak {peak} exceeded two-state reference {two_full_states}")
        self.assertIsInstance(coord, CoordinateState)
        # Migration bookkeeping is at most a small fraction of one state copy.
        tracemalloc.start()
        try:
            copied = copy.deepcopy(ck)
            _, copy_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, max(copy_peak, one_state_bytes) + (1 << 20))

    # -- CLI ----------------------------------------------------------------
    def test_cli_migration_and_q_file(self):
        out = Path(self.workdir.name) / "cli_dense.json"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = cli_main(["--input", str(self.ck_path), "--output", str(out),
                           "--transform", "dense-rot:129:0.73"])
        self.assertEqual(rc, 0)
        loaded = load(out)
        self.assertIsInstance(loaded, CoordinateState)
        expected_cli_q = dense_orthogonal_with_rotation(EMBED, seed=129, angle=0.73)
        np.testing.assert_allclose(loaded.coords.Q, expected_cli_q, atol=1e-14)
        qfile = Path(self.workdir.name) / "q.json"
        q2 = signed_permutation(EMBED, seed=9)
        qfile.write_text(json.dumps({"Q": q2.tolist()}))
        out2 = Path(self.workdir.name) / "cli_qfile.json"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = cli_main(["-i", str(out), "-o", str(out2), "--q-file", str(qfile)])
        self.assertEqual(rc, 0)
        loaded2 = load(out2)
        self.assertEqual(loaded2.coords.version, 2)
        np.testing.assert_allclose(loaded2.coords.Q, expected_cli_q @ q2, atol=1e-14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
