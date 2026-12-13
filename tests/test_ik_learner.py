"""Learned IK maps a tip target back toward the sampled joints."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from so101.ik_learner import IKLearner, sample_ik_pairs, train_ik_learner
from so101.kinematics import ee_xyz_mm


def test_sample_ik_pairs_shapes() -> None:
    x, y = sample_ik_pairs(8, seed=1)
    assert x.shape == (8, 9)
    assert y.shape == (8, 5)


def test_ik_learner_reaches_nearby_targets(tmp_path: Path) -> None:
    model, metrics = train_ik_learner(samples=400, epochs=25, batch_size=64, seed=3)
    assert metrics["n_train"] == 400
    q = np.array([5.0, -50.0, 40.0, 30.0, 0.0, 20.0], dtype=np.float64)
    target = np.asarray(ee_xyz_mm(q), dtype=np.float64)
    seed = q + np.array([4.0, -3.0, 2.0, -2.0, 1.0, 0.0])
    pred, err = model.predict(target, seed, refine=True)
    assert pred.shape == (6,)
    assert float(pred[5]) == float(seed[5])
    start_err = float(np.linalg.norm(np.asarray(ee_xyz_mm(seed)) - target))
    assert err < start_err
    assert err < 8.0

    path = tmp_path / "ik_learner.npz"
    model.save(path)
    loaded = IKLearner.load(path)
    again, err2 = loaded.predict(target, seed, refine=False)
    raw, err_raw = model.predict(target, seed, refine=False)
    np.testing.assert_allclose(again, raw, atol=1e-5)
    assert abs(err2 - err_raw) < 1e-4
