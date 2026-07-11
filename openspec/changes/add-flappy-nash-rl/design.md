# Design

## Context

Flappy Bird is single-agent, so a Nash equilibrium degenerates to the optimal policy.
To keep genuine Nash/CFR content we (a) use regret matching — CFR's policy-improvement
rule — as the learning rule in phase 1, and (b) make the game two-player zero-sum in
phase 2 by letting an adversary place pipe gaps, where a true Nash equilibrium exists
and self-play regret minimization provably converges (average strategies) in zero-sum
games.

## Goals / Non-Goals

- Goals: readable-from-scratch tabular core; live visual proof the agent learns and
  *why* (telemetry shows the regrets driving the policy); honest Nash content in phase 2.
- Non-Goals: pixel-input deep RL, gymnasium/stable-baselines dependencies, full CFR with
  counterfactual reach weighting (the game is perfect-information; advantage-based regret
  is the right minimal analogue), performance engineering (a table of ≤728 states needs none).

## Key Decisions

1. **Advantage-based regret (ARM-style) over vanilla Q-learning.** Q learned by
   expected-SARSA; cumulative regret `R[s,a] += Q[s,a] − σ(s)·Q[s,·]`; policy by regret
   matching over positive regrets. Same fixed points as CFR's regret matching, and the
   telemetry (regret bars driving policy bars) is the pedagogical payload.
2. **ε-exploration is mandatory** (found live): with ε = 0, an action whose regret goes
   negative gets probability 0, is never sampled, its Q never updates, and the agent locks
   in (observed: flat ~5-step survival over 3,000 episodes, 26 states discovered).
3. **Physics: flap impulse −3, gravity +1** (found live): impulse −6 made one flap
   near-lethal; −3 yields a hoverable ~6-unit oscillation vs. a 12-unit gap.
4. **Average strategy tracked from day one.** Regret-matching *current* strategy
   oscillates; Nash convergence claims in phase 2 are about the *average* strategy
   `σ̄(s,a) = strategy_sum[s,a] / visits[s]`. Cheap to accumulate in phase 1, required
   in phases 2–3 (the student distills σ̄, not σ).
5. **marimo as the runtime** with the cell/state discipline in `project.md`. The notebook
   is the app: sliders + run button for training, `mo.state` for history, refresh-driven
   autoplay for the replay.

## Risks / Trade-offs

- Tabular discretization caps skill (coarse buckets near the gap). Acceptable: the point
  is the learning dynamics, not a high score. Bucket boundaries are spec'd; tune only if
  acceptance criteria fail.
- Phase 2 adversary makes the game much harder for the bird; survival numbers under Nash
  play will be far below phase 1. The acceptance criterion is strategy convergence
  (exploitability proxy shrinking), not survival time.

## Open Questions

- None blocking. Phase 3 network size (default 2×64 MLP) may be tuned freely.
