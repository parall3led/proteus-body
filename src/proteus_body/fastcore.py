"""Optional compiled substep loop, built on first use with the system compiler.

`FastBodyEnv` is `BodyEnv` with that loop swapped in. NumPy stays the reference:
train on this one, score on `BodyEnv`.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .env import BodyEnv, Terrain

SOURCE = Path(__file__).with_suffix(".c")
FIELDS = ("dt", "joint_stiffness", "joint_damping", "joint_limit_stiffness", "ground_y",
          "ground_stiffness", "ground_damping", "velocity_damping", "max_speed", "max_omega",
          "joint_friction", "no_load_speed")


class Params(ctypes.Structure):
    _fields_ = [(name, ctypes.c_float) for name in FIELDS]


@functools.cache
def library():
    """Compile once per source version. None when there is no C compiler."""
    compiler = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        return None
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "proteus-body"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"fastcore-{hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]}.so"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            built = Path(tmp) / "fastcore.so"
            for tune in (["-march=native"], []):     # not every compiler accepts it
                done = subprocess.run([compiler, "-O3", *tune, "-ffast-math", "-shared", "-fPIC",
                                       str(SOURCE), "-o", str(built), "-lm"],
                                      capture_output=True, text=True)
                if done.returncode == 0:
                    break
            else:
                raise RuntimeError(f"could not compile {SOURCE.name}:\n{done.stderr}")
            built.replace(target)     # atomic, so parallel runs cannot clash
    lib = ctypes.CDLL(str(target))
    array = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    lib.proteus_substeps.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(Params)] + 20 * [array]
    lib.proteus_substeps.restype = None
    return lib


class FastBodyEnv(BodyEnv):
    def _integrate(self, torques):
        cfg, body = self.cfg, self.body
        def per_body(value):
            return np.broadcast_to(np.asarray(value, np.float32), self.B).copy()
        land = cfg.terrain or Terrain()
        library().proteus_substeps(
            self.B, cfg.substeps, Params(*(getattr(cfg, name) for name in FIELDS)),
            self.pos, self.vel, self.theta, self.omega, self._segment_half_lengths(),
            self._segment_masses(), self._segment_inertias(), per_body(cfg.gravity),
            per_body(cfg.friction), torques, body.torque_cap, body.hip_limit, body.knee_limit_lo,
            body.knee_limit_hi, per_body(land.slope), per_body(land.bump),
            per_body(2 * np.pi / np.asarray(land.bump_length)), per_body(land.start),
            self.contact_left, self.contact_right)
