# Draft marimo cell bodies from the live molab pairing session (2026-07-11).
# STATUS: all cells ran without errors on molab; training did NOT yet meet acceptance —
# two fixes were identified live but the sandbox expired before they were re-verified:
#   FIX 1 (env):   FLAP_V must be -3.0, not -6.0 (a -6 flap is near-lethal)
#   FIX 2 (agent): act() must mix epsilon-exploration (pure regret matching locks in:
#                  3,000 episodes flatlined at ~5-step survival, 26 states discovered)
# Neither fix is applied below — this is the verbatim last-known-ran draft. The specs
# in openspec/changes/add-flappy-nash-rl/ are the source of truth; this file just saves
# retyping. Each block below is one marimo cell body, separated by `# --- cell ---`.

# --- cell: imports ---
import marimo as mo
import numpy as np
import matplotlib.pyplot as plt

# --- cell: env ---
# Minimal Flappy Bird in grid units: bird fixed at x=0, world scrolls left.
GRAVITY = 1.0
FLAP_V = -6.0  # KNOWN BAD — spec says -3.0 (FIX 1)
PIPE_SPEED = 1.0
PIPE_SPACING = 26.0
GAP_HALF = 6.0
WORLD_H = 40.0
PIPE_W = 1.0  # half-width; collision when |pipe_x| <= PIPE_W


class FlappyEnv:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def _gap(self):
        return float(self.rng.uniform(GAP_HALF + 2, WORLD_H - GAP_HALF - 2))

    def reset(self):
        self.y, self.v = WORLD_H / 2, 0.0
        self.pipes = [(20.0, self._gap()), (20.0 + PIPE_SPACING, self._gap())]
        self.score = 0
        return self.obs()

    def next_pipe(self):
        for px, gy in self.pipes:
            if px >= -PIPE_W:
                return px, gy
        return self.pipes[-1]

    def obs(self):
        px, gy = self.next_pipe()
        return px, self.y - gy, self.v

    def step(self, flap):
        self.v = FLAP_V if flap else self.v + GRAVITY
        self.y += self.v
        self.pipes = [(px - PIPE_SPEED, gy) for px, gy in self.pipes]
        if self.pipes[0][0] < -2 * PIPE_W:
            self.pipes = self.pipes[1:] + [(self.pipes[-1][0] + PIPE_SPACING, self._gap())]
            self.score += 1
        px, gy = self.next_pipe()
        dead = (
            self.y <= 0
            or self.y >= WORLD_H
            or (abs(px) <= PIPE_W and abs(self.y - gy) > GAP_HALF)
        )
        return self.obs(), 0.0 if dead else 1.0, dead

# --- cell: discretize ---
N_ACTIONS = 2  # 0 = glide, 1 = flap


def discretize(obs):
    """Bucket (dist to pipe, height vs gap center, velocity) into a small table key."""
    px, dy, v = obs
    return (
        min(int(px // 4), 7),
        int(np.clip(dy // 3, -6, 6)) + 6,
        int(np.clip(v // 3, -3, 3)) + 3,
    )

# --- cell: agent ---
class RegretAgent:
    """Tabular advantage-based regret minimization.

    Q[s,a] learned by expected-SARSA; cumulative regret R[s,a] += Q[s,a] - V(s).
    Policy = regret matching: sigma(a) proportional to max(R[s,a], 0) — CFR's update rule.
    """

    def __init__(self, alpha=0.1, gamma=0.99):
        self.Q, self.R = {}, {}
        self.alpha, self.gamma = alpha, gamma

    def policy(self, s):
        r = np.maximum(self.R.get(s, np.zeros(N_ACTIONS)), 0.0)
        total = r.sum()
        return r / total if total > 0 else np.full(N_ACTIONS, 1 / N_ACTIONS)

    def act(self, s, rng):  # KNOWN BAD — spec requires eps-exploration here (FIX 2)
        return int(rng.random() < self.policy(s)[1])

    def update(self, s, a, reward, s2, done):
        q = self.Q.setdefault(s, np.zeros(N_ACTIONS))
        q2 = self.Q.get(s2, np.zeros(N_ACTIONS))
        target = reward + (0.0 if done else self.gamma * float(self.policy(s2) @ q2))
        q[a] += self.alpha * (target - q[a])
        r = self.R.setdefault(s, np.zeros(N_ACTIONS))
        r += q - float(self.policy(s) @ q)


agent = RegretAgent()

# --- cell: ui ---
episodes_slider = mo.ui.slider(100, 5000, value=1000, step=100, label="episodes per run")
train_button = mo.ui.run_button(label="Train 🐦")
get_history, set_history = mo.state([])
mo.hstack([episodes_slider, train_button], justify="start")

# --- cell: train ---
if train_button.value:
    _rng = np.random.default_rng(len(agent.R))
    _env = FlappyEnv(seed=len(agent.R))
    _log = []
    for _ep in range(episodes_slider.value):
        _obs = _env.reset()
        _s = discretize(_obs)
        _done, _steps = False, 0
        while not _done and _steps < 2000:
            _a = agent.act(_s, _rng)
            _obs, _reward, _done = _env.step(_a)
            _s2 = discretize(_obs)
            agent.update(_s, _a, _reward, _s2, _done)
            _s = _s2
            _steps += 1
        _log.append((_steps, _env.score))
    set_history(lambda h: h + _log)  # updater form — calling get_history here self-loops

train_status = f"{len(agent.R)} states discovered"
train_status

# --- cell: learning curve ---
_h = get_history()
if _h:
    _steps = np.array([s for s, _ in _h], dtype=float)
    _w = max(1, len(_steps) // 100)
    _avg = np.convolve(_steps, np.ones(_w) / _w, mode="valid")
    _fig, _ax = plt.subplots(figsize=(8, 3))
    _ax.plot(_avg, color="#f59e0b")
    _ax.set_xlabel("episode")
    _ax.set_ylabel(f"survival steps ({_w}-ep avg)")
    _ax.set_title(f"{len(_h)} episodes · best {int(_steps.max())} steps")
    _out = _fig
else:
    _out = mo.md("*Train to see the learning curve.*")
_out

# --- cell: replay frames ---
_ = train_status  # re-run replay after each training run
_env = FlappyEnv(seed=123)
_obs = _env.reset()
frames = []
playhead = {"i": 0}
_done = False
while not _done and len(frames) < 600:
    _s = discretize(_obs)
    _pol = agent.policy(_s)
    frames.append({
        "y": _env.y,
        "v": _env.v,
        "pipes": list(_env.pipes),
        "score": _env.score,
        "obs": _obs,
        "policy": _pol,
        "R": agent.R.get(_s, np.zeros(N_ACTIONS)).copy(),
        "Q": agent.Q.get(_s, np.zeros(N_ACTIONS)).copy(),
        "flap": int(np.argmax(_pol)),
    })
    _obs, _r, _done = _env.step(frames[-1]["flap"])
mo.md(
    f"**Replay** (greedy policy): survived **{len(frames)}** steps, "
    f"score **{frames[-1]['score']}** — scrub or hit ▶ below"
)

# --- cell: scrub controls ---
frame_slider = mo.ui.slider(0, max(len(frames) - 1, 0), value=0, label="frame")
play_refresh = mo.ui.refresh(options=["100ms", "250ms", "500ms"])
mo.hstack([frame_slider, play_refresh], justify="start", gap=2)

# --- cell: dashboard render ---
_ = play_refresh.value
playhead["i"] += 1
_idx = (frame_slider.value + playhead["i"] - 1) % len(frames)
_f = frames[_idx]

_fig = plt.figure(figsize=(11, 5.5))
_gs = _fig.add_gridspec(3, 2, width_ratios=[1.5, 1], hspace=0.55, wspace=0.25)

_game = _fig.add_subplot(_gs[:, 0])
for _px, _gy in _f["pipes"]:
    _game.add_patch(plt.Rectangle((_px - PIPE_W, 0), 2 * PIPE_W, _gy - GAP_HALF, color="#16a34a"))
    _game.add_patch(
        plt.Rectangle((_px - PIPE_W, _gy + GAP_HALF), 2 * PIPE_W, WORLD_H - _gy - GAP_HALF, color="#16a34a")
    )
_game.add_patch(plt.Circle((0, _f["y"]), 0.8, color="#f59e0b", zorder=5))
if _f["flap"]:
    _game.annotate("FLAP", (0, _f["y"] + 2.2), ha="center", color="#dc2626", fontweight="bold")
_game.set_xlim(-6, 45)
_game.set_ylim(0, WORLD_H)
_game.set_aspect("equal")
_game.axis("off")
_px0, _dy0, _v0 = _f["obs"]
_game.set_title(f"t={_idx} · score {_f['score']} · dx={_px0:.0f} dy={_dy0:+.1f} v={_v0:+.1f}")

_labels = ["glide", "flap"]
_colors = ["#94a3b8", "#f59e0b"]

_axp = _fig.add_subplot(_gs[0, 1])
_axp.bar(_labels, _f["policy"], color=_colors)
_axp.set_ylim(0, 1)
_axp.set_title("policy σ(s) — regret matching", fontsize=9)

_axr = _fig.add_subplot(_gs[1, 1])
_axr.bar(_labels, np.maximum(_f["R"], 0), color=_colors)
_axr.set_title("cumulative regret R⁺(s,·)", fontsize=9)

_axy = _fig.add_subplot(_gs[2, 1])
_axy.plot([fr["y"] for fr in frames], color="#cbd5e1", lw=1)
_axy.plot(_idx, _f["y"], "o", color="#f59e0b")
_axy.set_ylim(0, WORLD_H)
_axy.set_title("altitude over episode", fontsize=9)

_fig
