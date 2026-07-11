# Project Context

## Purpose

Teach an AI to play Flappy Bird using **regret minimization** — the policy-improvement
machinery at the heart of CFR (counterfactual regret minimization), the algorithm family
behind superhuman poker AIs (Libratus, Pluribus, Equilibre Technologies' work). Built from
first principles as a portfolio-grade demonstration: the same math transfers to poker AI
and quantitative-trading strategy work.

Three phases:
1. **Regret matching** (single-agent): tabular advantage-based regret minimization on a
   discretized Flappy Bird.
2. **Adversarial self-play** (two-player zero-sum): an adversary places pipe gaps; bird vs.
   adversary converges toward a true Nash equilibrium — poker-AI machinery in miniature.
3. **Student model** (optional, GPU): distill the tabular average strategy into a small
   neural net; uses the Blackwell GPU on molab when available.

## Tech Stack

- Python 3.13, numpy (tabular core — no deep-RL frameworks in phases 1–2)
- marimo notebook as the deliverable runtime (developed live on molab sandboxes)
- matplotlib for the game render + telemetry dashboard
- torch only in phase 3 (student distillation); CUDA optional — everything in phases 1–2
  must run CPU-only in seconds-to-minutes

## Project Conventions

- **Essentialist minimalism**: smallest precise expression; no frameworks where a dict
  and a numpy array suffice. Tabular before neural.
- **marimo contract**: no cyclic cell deps, one owning cell per public name, `_private`
  names for intermediates. Notebook state flows through `mo.state`; training is triggered
  by `mo.ui.run_button`, never on import.
- **molab sandboxes are ephemeral** (they expire; we lost one mid-session). This repo is
  the source of truth; the notebook file must be committed after every working milestone.
- **Binary truth**: no "it learns" claims without a printed early-vs-late comparison from
  an actual training run.

## Domain Notes (lessons already paid for)

- **Regret-matching lock-in**: pure regret matching gives probability 0 to actions with
  negative cumulative regret; a never-sampled action's Q never updates, so the agent locks
  into gliding and dies forever. Exploration (ε ≈ 0.1) is REQUIRED, mirroring why sampled
  CFR variants (outcome sampling MCCFR) use exploration.
- **Physics tuning matters**: with gravity +1/step, a flap impulse of −6 made a single flap
  near-lethal (bird overshoots into the ceiling over the long recovery arc). Impulse −3
  gives a hover cycle with ~6-unit amplitude vs. a 12-unit gap — learnable.
