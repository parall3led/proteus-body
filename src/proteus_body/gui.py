"""Explore changes to the world or policy during an ongoing rollout."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, RadioButtons, Slider
import numpy as np

from .env import BodyEnv, EnvConfig
from .morphology import BodyBatch, MorphologyConfig
from .observations import build_obs
from . import policies
from .replay import BodyView, INK, PAPER, TEAL


class Tuner:
    def __init__(self, run, seed):
        self.rng = np.random.default_rng(seed)
        body = BodyBatch.from_config(MorphologyConfig(), 1, self.rng)
        cfg = EnvConfig()
        self.env = BodyEnv(cfg, body, self.rng)
        self.dt = cfg.dt * cfg.substeps
        self.obs = build_obs(self.env)
        self.paused = False
        self.status = ""
        self.agents = {"periodic": policies.PeriodicGaitAgent(
            policies.PeriodicGaitConfig(dt=self.dt))}
        if (run / "policy.npz").exists():
            agent = policies.load_agent(run / "policy.npz")
            self.agents[agent.name] = agent

        self.fig = plt.figure(figsize=(9, 6), facecolor=PAPER)
        self.fig.canvas.manager.set_window_title("Proteus Body")
        ax = self.fig.add_axes([.04, .35, .92, .57], projection="3d")
        self.view = BodyView(ax)
        ax.set_title("PROTEUS BODY    /    LIVE", loc="left", color=INK, weight="bold")
        self.selector = RadioButtons(self.fig.add_axes([.72, .135, .23, .11]),
                                     list(self.agents), active=len(self.agents)-1)
        self.selector.on_clicked(self.select)
        self.agent = self.agents[self.selector.value_selected]
        self.gravity = self.slider(.20, "Gravity (m/s²)", 1, 20, cfg.gravity)
        self.friction = self.slider(.13, "Friction", 0, 2, cfg.friction)
        self.strength = self.slider(.06, "Torque cap (N m)", 0, 40, body.torque_cap[0, 0])
        self.pause = Button(self.fig.add_axes([.72, .04, .11, .07]), "Pause")
        self.pause.on_clicked(self.toggle)
        self.restart = Button(self.fig.add_axes([.84, .04, .11, .07]), "Reset")
        self.restart.on_clicked(self.reset)
        self.draw()

    def slider(self, y, name, lo, hi, value):
        return Slider(self.fig.add_axes([.19, y, .42, .035]), name, lo, hi,
                      valinit=value, color=TEAL, valfmt="%.2f")

    def select(self, name):
        self.agent = self.agents[name]
        self.agent.reset()
        self.draw()

    def toggle(self, _):
        if self.env.done[0]:
            self.reset(None)
            return
        self.paused = not self.paused
        self.pause.label.set_text("Resume" if self.paused else "Pause")
        self.draw()

    def reset(self, _):
        self.obs = self.env.reset()
        self.agent.reset()
        self.view.center = 0.
        self.status = ""
        self.pause.label.set_text("Resume" if self.paused else "Pause")
        self.draw()

    def draw(self):
        label = self.agent.name + self.status
        self.view.draw(self.env.segment_endpoints()[0], self.env.t[0] * self.dt, label)
        self.fig.canvas.draw_idle()

    def tick(self, _):
        if self.paused or self.env.done[0]:
            return
        self.env.cfg.gravity = self.gravity.val
        self.env.cfg.friction = self.friction.val
        self.env.body.torque_cap.fill(self.strength.val)
        action = self.agent.act(self.obs, self.rng)
        torque = policies.scale_normalized_torques(action, self.env.body)
        obs, reward, done, info = self.env.step(torque)
        self.agent.observe(self.obs, action, reward, done)
        self.obs = obs
        if done[0]:
            self.status = " / fell" if info["fell"][0] else " / complete"
            self.pause.label.set_text("Run again")
        self.draw()

    def show(self):
        self.animation = FuncAnimation(self.fig, self.tick, interval=1000 * self.dt,
                                       cache_frame_data=False)
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="main")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    Tuner(Path("results/runs") / args.run_id, args.seed).show()
