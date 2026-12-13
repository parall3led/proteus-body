import mujoco as mj
import numpy as np

from proteus_body.studio import scene, sync
from proteus_body.train import world


def test_visual_links_track_physics_without_modifying_state():
    env = world(np.random.default_rng(1), 1)
    env.step(np.array([[3, 1, -2, 4]]))
    source = env.data[0]
    before = source.qpos.copy()
    model = scene()
    data = mj.MjData(model)
    sync(model, data, source)
    np.testing.assert_allclose(data.xpos[1:], source.xpos[1:])
    np.testing.assert_allclose(data.xmat[1:], source.xmat[1:], atol=1e-10)
    np.testing.assert_array_equal(source.qpos, before)
