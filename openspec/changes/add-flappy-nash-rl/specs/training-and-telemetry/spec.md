# training-and-telemetry

## ADDED Requirements

### Requirement: Interactive marimo training loop

The deliverable SHALL be a marimo notebook (`notebook.py`) obeying the marimo contract in
`openspec/project.md`, with: an episodes-per-run slider (100–5000) and a
`mo.ui.run_button` that trains the shared agent in place; episode results `(steps,
score)` accumulated via `mo.state` using the updater form (`set_history(lambda h: h +
log)` — never call the getter in the training cell, which self-loops); and a status
string cell (e.g. states discovered) that downstream cells reference so replay re-runs
after each training run. Episodes SHALL be capped at 2,000 steps.

#### Scenario: Repeated training accumulates

- **WHEN** the train button is clicked twice with 1,000 episodes selected
- **THEN** the agent tables reflect all 2,000 episodes and the history holds 2,000
  entries, without the training cell retriggering itself

### Requirement: Learning curve with verified improvement

The notebook SHALL plot survival steps per episode as a moving average (window =
max(1, N/100)) and the implementation SHALL be verified by an actual training run
printing early-vs-late statistics. Acceptance (binary, from a fresh agent, ≤ 20,000
episodes): mean survival over the last 200 episodes ≥ 10× the first 200 episodes' mean
(untrained baseline ≈ 5 steps), AND best greedy-replay episode passes ≥ 3 pipes. If
unmet, tune only `alpha`, `eps`, episode count, or bucket boundaries — not the reward.

#### Scenario: Claiming the agent learns

- **WHEN** implementation is complete and training has run
- **THEN** the transcript shows printed early-mean, late-mean, and best-pipes numbers
  meeting the thresholds (no claim without the printout)

### Requirement: Side-by-side game + telemetry dashboard

The notebook SHALL record a greedy (ε = 0) replay after each training run — per frame:
bird y and v, pipe list, score, observation, σ(s), R[s]⁺, Q[s], and chosen action — and
render a single figure with the game view on the left (pipes, bird, FLAP annotation on
flap frames, title showing t/score/dx/dy/v) and a right column of telemetry: policy bars
σ(s), positive-regret bars R⁺(s,·), and the full-episode altitude trace with the current
frame marked. A frame slider SHALL scrub the replay and a `mo.ui.refresh` control SHALL
drive autoplay by advancing a playhead counter (index = (slider + playhead) mod
len(frames)).

#### Scenario: Watching the policy drive the bird

- **WHEN** the user scrubs to any frame
- **THEN** the game view and all telemetry panels show that same timestep, and on flap
  frames the flap policy bar is visibly the larger one
