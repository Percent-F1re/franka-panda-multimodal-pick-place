"""Test per-reset A4 parameter restoration with a mock MuJoCo model."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


def load_physics_class():
    model = types.ModuleType("mujoco")
    model.mj_setConst = lambda m, d: None
    model.mjtObj = types.SimpleNamespace(mjOBJ_SITE=5)
    model.mj_name2id = lambda m, kind, name: -1
    core = types.ModuleType("envs.panda_dual_controller")
    envs = types.ModuleType("envs")
    envs.__path__ = []

    class FakeModel:
        ngeom = 5
        geom_bodyid = np.array([0, 2, 3, 4, 5], dtype=int)
        geom_contype = np.array([0, 1, 1, 1, 1], dtype=int)
        geom_conaffinity = np.array([0, 1, 1, 1, 1], dtype=int)
        body_mass = np.array([0., 0., .2, 1., 1., 1.])
        body_inertia = np.ones((6, 3), dtype=float) * .1
        geom_friction = np.ones((5, 3), dtype=float)

    class FakeParent:
        def __init__(self, **kwargs):
            self.model = FakeModel()
            self.data = object()
            self.cube, self.cube_geom, self.table_geom = 2, 1, 2
            self.left, self.right = 4, 5
            self.target_xy = np.array([0.5, 0.0])
            self.closed = False
            self.reset(seed=0)

        def reset(self, *, seed=None, options=None):
            if hasattr(self, "_before_original_settle"):
                self._before_original_settle()
            self.target_xy = np.array([0.5, 0.0])
            if hasattr(self, "_after_original_target_set"):
                self._after_original_target_set()
            return np.zeros(46), {}

        def close(self):
            self.closed = True

    core.PandaDualControllerEnv = FakeParent
    p = Path(__file__).resolve().parents[1] / "envs" / "panda_domain_randomization.py"
    with patch.dict(sys.modules, {"mujoco": model, "envs": envs,
                                  "envs.panda_dual_controller": core}):
        spec = importlib.util.spec_from_file_location("robustness_physics_under_test", p)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.RobustPandaDualControllerEnv


class TestPhysics(unittest.TestCase):
    def test_reset_restores_and_scales(self):
        cls = load_physics_class()
        env = cls()
        baseline_mass = env.model.body_mass.copy()
        baseline_inertia = env.model.body_inertia.copy()
        baseline_friction = env.model.geom_friction.copy()
        _, info = env.reset(seed=90000, options={
            "mass_scale": 1.5, "friction_scale": 0.5
        })
        self.assertEqual(info["mass_scale"], 1.5)
        self.assertEqual(info["friction_scale"], 0.5)
        self.assertAlmostEqual(env.model.body_mass[env.cube], .3)
        np.testing.assert_allclose(env.model.body_inertia[env.cube], baseline_inertia[env.cube] * 1.5)
        for gid in env._affected_friction_geom_ids:
            np.testing.assert_allclose(env.model.geom_friction[gid], baseline_friction[gid] * .5)
        _, info = env.reset(seed=90000)
        self.assertEqual(info["mass_scale"], 1.0)
        np.testing.assert_allclose(env.model.body_mass, baseline_mass)
        np.testing.assert_allclose(env.model.body_inertia, baseline_inertia)
        np.testing.assert_allclose(env.model.geom_friction, baseline_friction)
        env.reset(seed=90000, options={"mass_scale": .5})
        env.close()
        np.testing.assert_allclose(env.model.body_mass, baseline_mass)
        self.assertTrue(env.closed)


if __name__ == "__main__":
    unittest.main()
