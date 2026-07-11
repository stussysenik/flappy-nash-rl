# Add Flappy Bird Regret-Matching RL (env, agent, telemetry, self-play, student)

## Why

We want a first-principles, visually demonstrable implementation of Nash-equilibrium-style
RL (regret minimization / CFR machinery, Equilibre-style) on a game everyone can read at a
glance. A live prototype was built in a molab marimo session and validated structurally;
the sandbox expired, and this change captures the full design — including two bugs found
live (regret lock-in without exploration; over-strong flap impulse) — so it can be
implemented cleanly and actually trained to a verified result.

## What Changes

- Add a minimal Flappy Bird environment (numpy, grid units, ~60 LOC).
- Add a tabular advantage-based regret-minimization agent (regret-matching policy,
  expected-SARSA Q, ε-exploration, cumulative average strategy).
- Add a marimo notebook with interactive training and a side-by-side dashboard: game view
  on the left, live telemetry (policy σ(s), cumulative regrets R⁺, Q-values, altitude
  trace) on the right, with frame scrubbing and autoplay.
- Add phase 2: adversarial pipe-placer trained by self-play (two-player zero-sum →
  approximate Nash), with an exploitability-proxy check.
- Add phase 3 (optional, gated on GPU availability): distill the tabular average strategy
  into a small torch MLP ("student model").

## Impact

- Affected specs: `flappy-env`, `regret-agent`, `training-and-telemetry`,
  `adversarial-selfplay`, `student-model` (all new)
- Affected code: new repo — `notebook.py` (marimo), no other source files required for
  phases 1–2
- Runs CPU-only for phases 1–2 (a 3,000-episode run took ~0.3 s in the live session);
  phase 3 wants CUDA (Blackwell on molab) but must degrade to CPU
