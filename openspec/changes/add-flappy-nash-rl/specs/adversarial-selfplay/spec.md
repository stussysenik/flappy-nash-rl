# adversarial-selfplay

## ADDED Requirements

### Requirement: Adversarial pipe-placer (two-player zero-sum game)

The system SHALL add a second regret-matching agent — the adversary — that chooses each
newly spawned pipe's gap center from 5 discrete options (evenly spaced across the legal
gap-center range) at the moment the environment appends a pipe. The adversary's state
SHALL be the 3-tuple (previous pipe's gap-center option index, bird `dy_bucket`, bird
`v_bucket`) and its reward SHALL be exactly the negation of the bird's (−1 per bird
survival step), making the game zero-sum. The adversary SHALL reuse the same agent class
as the bird (regret matching, expected SARSA, ε-exploration, average strategy) — no
second implementation.

#### Scenario: Zero-sum accounting

- **WHEN** an episode ends after T survival steps
- **THEN** the bird's return is +T and the adversary's is −T

### Requirement: Self-play training converges toward Nash

The notebook SHALL train bird and adversary simultaneously by self-play (both update
every step from their own (s, a, r, s') views) and SHALL report an exploitability proxy
each evaluation round: freeze one side's average strategy σ̄, train a fresh best-response
against it for a fixed episode budget, and record the best-response value gain; likewise
for the other side. Acceptance: the summed proxy decreases from round 1 to the final
round, and both sides' average strategies stabilize (max per-state change in σ̄ below
0.05 over the last two rounds). Survival time under Nash play is NOT an acceptance
criterion (the adversary makes the game hard by design).

#### Scenario: Nash claim is measured, not asserted

- **WHEN** self-play training completes
- **THEN** the notebook displays the exploitability-proxy curve over rounds and the claim
  of approximate equilibrium cites its final value

#### Scenario: Comparing Nash pipes to random pipes

- **WHEN** the trained bird's greedy policy is replayed under (a) the adversary's average
  strategy and (b) uniform-random gap placement
- **THEN** the dashboard shows both replays' survival, demonstrating the adversary found
  genuinely harder pipe sequences
