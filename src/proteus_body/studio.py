"""Render live MuJoCo transforms with a separate, purely visual robot model."""
import argparse


import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

from .train import RUNS, world, build_obs, advance, load_agent

WIDTH, HEIGHT = 960, 540


def scene():
    # The five mocap bodies follow the physical links. Decorative geometry
    # never contributes contacts, inertia or actuator forces to training.
    def geom(shape, size, pos, material, rotation=""):
        return f'<geom type="{shape}" size="{size}" pos="{pos}" material="{material}" {rotation}/>'

    def hub(z, accent):
        parts = []
        for radius, span, mat in [(.054, .041, "carbon"), (.045, .045, "steel"),
                                  (.036, .047, accent), (.03, .049, "carbon"),
                                  (.012, .051, "steel")]:
            parts.append(geom("cylinder", f"{radius} {span}", f"0 0 {z}", mat,
                              'euler="90 0 0"'))
        return "".join(parts)

    body = geom("box", ".052 .164 .044", "0 0 0", "shell")
    body += geom("box", ".055 .145 .027", "0 0 0", "carbon")
    body += geom("box", ".056 .069 .006", "0 0 .006", "ice")
    for sign in (-1, 1):
        body += geom("box", ".053 .013 .046", f"0 {sign*.135} 0", "steel")
        for k in range(4):
            body += geom("box", ".027 .004 .002", f"0 {sign*(.065+k*.015)} .044", "carbon")
    links = [body]
    for accent in ("ice", "amber"):
        for shin in (False, True):
            part = hub(0, accent)
            part += geom("capsule", ".023 .119", "0 0 -.15", "carbon")
            part += geom("box", ".029 .027 .079", "0 0 -.133", "shell")
            part += geom("box", ".03 .028 .009", "0 0 -.199", accent)
            for sign in (-1, 1):
                part += geom("box", ".01 .002 .047", f"0 {sign*.028} -.122", "steel")
                part += geom("box", ".004 .003 .035", f"0 {sign*.029} -.122", "carbon")
            part += geom("cylinder", ".024 .026", "0 0 -.242", "steel")
            if shin:
                part += geom("sphere", ".03", "0 0 -.30", "carbon")
                part += geom("cylinder", ".03 .009", "0 0 -.28", accent)
            links.append(part)
    robot = "".join(f'<body mocap="true">{link}</body>' for link in links)
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <visual>
        <global offwidth="{WIDTH}" offheight="{HEIGHT}" fovy="33"/>
        <quality shadowsize="2048" offsamples="4"/>
        <headlight ambient=".35 .37 .42" diffuse=".44 .46 .5" specular=".4 .4 .4"/>
        <map fogstart="2" fogend="5"/>
        <rgba fog=".05 .08 .13 1"/>
      </visual>
      <statistic extent="1" center="0 0 .3"/>
      <asset>
        <texture name="tiles" type="2d" builtin="checker" mark="edge"
          rgb1=".11 .15 .21" rgb2=".12 .16 .22" markrgb=".22 .3 .36" width="256" height="256"/>
        <material name="floor" texture="tiles" texuniform="true" texrepeat="2 2" reflectance=".14"/>
        <material name="shell" rgba=".84 .91 .98 1" specular=".7" shininess=".5"/>
        <material name="carbon" rgba=".055 .079 .11 1" specular=".5"/>
        <material name="steel" rgba=".33 .41 .5 1" specular=".9"/>
        <material name="ice" rgba=".04 .88 .95 1" emission=".45"/>
        <material name="amber" rgba="1 .36 .045 1" emission=".4"/>
      </asset>
      <worldbody>
        <light pos="1 -1 2" dir="-.5 .5 -1" diffuse=".82 .8 .74"/>
        <light pos="-.6 1 1" dir=".6 -1 -.6" diffuse=".28 .6 .95" castshadow="false"/>
        <geom type="plane" size="0 0 .1" material="floor"/>
        {robot}
      </worldbody>
    </mujoco>""")


def sync(model, data, source):
    data.mocap_pos[:] = source.xpos[1:]
    data.mocap_quat[:] = source.xquat[1:]
    mj.mj_forward(model, data)


def overlay(image, env, name):
    draw = ImageDraw.Draw(image, "RGBA")
    white, muted, cyan = "#ecf5ff", "#9fb8d1", "#54edec"
    def label(x, y, text, size=14, color=white, bold=False):
        prop = font_manager.FontProperties(family="DejaVu Sans" if bold else "DejaVu Sans Mono",
                                           weight="bold" if bold else "normal")
        draw.text((x, y), text, font=ImageFont.truetype(font_manager.findfont(prop), size), fill=color)

    draw.rounded_rectangle((24, 24, 271, 109), 12, fill=(7, 16, 28, 222))
    label(42, 38, "PROTEUS", 24, white, True)
    label(186, 44, " /  3D", 14, cyan)
    label(42, 78, f"MUJOCO   /   {name.upper()}", 14, muted)
    draw.rounded_rectangle((24, 334, 225, 516), 12, fill=(7, 16, 28, 222))
    label(42, 351, "TORQUE  ±22 Nm", 14, muted)
    for k, joint in enumerate(("L HIP", "L KNEE", "R HIP", "R KNEE")):
        y = 394 + k * 31
        label(42, y - 10, joint, 13)
        draw.line((108, y, 206, y), "#344456", 5)
        draw.line((157, y, 157 + 49 * env.last_torque[0, k] / 22, y),
                  cyan if k < 2 else "#ff9148", 5)
        draw.line((157, y - 5, 157, y + 5), white)
    draw.rounded_rectangle((735, 390, 936, 516), 12, fill=(7, 16, 28, 222))
    for k, (key, value) in enumerate([("TIME", env.data[0].time), ("HEIGHT", env.torso_height()[0]),
                                      ("TRAVEL", env.dx_from_start()[0])]):
        label(753, 406 + 36*k, key, 14, muted)
        label(832, 405 + 36*k, f"{value:+.2f} {'s' if not k else 'm'}", 16)
    return image


def render(path, seed=7, live=False):
    rng = np.random.default_rng(seed)
    env = world(rng, 1)
    agent = load_agent(path / "policy.npz")
    obs = build_obs(env)
    model = scene()
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 132, -20, 1.62
    cam.lookat[:] = [0, 0, .34]
    if live:
        import mujoco.viewer as viewer
        import time
        with viewer.launch_passive(model, data) as window:
            window.cam.azimuth, window.cam.elevation, window.cam.distance = 132, -20, 1.62
            window.cam.lookat[:] = cam.lookat
            while window.is_running():
                with window.lock():
                    sync(model, data, env.data[0])
                window.sync()
                time.sleep(.04)
                if env.done[0]:
                    obs = env.reset()
                    agent.reset()
                else:
                    obs, _, _ = advance(env, agent, obs, rng)
        return
    frames = []
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        while True:
            sync(model, data, env.data[0])
            cam.lookat[0] = env.pos[0, 0, 0]
            renderer.update_scene(data, camera=cam)
            frame = overlay(Image.fromarray(renderer.render()), env, agent.name)
            if not frames:
                frame.save(path / "studio.png")
            frames.append(frame)
            if env.done[0]:
                break
            obs, _, _ = advance(env, agent, obs, rng)
    frames[0].save(path / "studio.webp", save_all=True, append_images=frames[1:],
                   duration=60, loop=0, quality=85)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-id", default="upright")
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--live", action="store_true")
    args = cli.parse_args()
    render(RUNS / args.run_id, args.seed, args.live)
