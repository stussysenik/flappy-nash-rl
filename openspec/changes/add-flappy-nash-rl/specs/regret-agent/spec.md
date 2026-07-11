# regret-agent

## ADDED Requirements

### Requirement: State discretization

The system SHALL discretize observations into table keys with exactly these buckets
(≤ 728 states total, 2 actions: 0 = glide, 1 = flap):

- `dx_bucket = min(int(pipe_dx // 4), 7)` — 8 buckets
- `dy_bucket = int(clip((y − gap_y) // 3, −6, 6)) + 6` — 13 buckets
- `v_bucket = int(clip(v // 3, −3, 3)) + 3` — 7 buckets

#### Scenario: Bounded key space

- **WHEN** any reachable observation is discretized
- **THEN** the key is a 3-tuple of ints within (0–7, 0–12, 0–6)

### Requirement: Advantage-based regret-minimization agent

The system SHALL provide a tabular agent with dict-of-numpy-array tables `Q`, `R`
(cumulative regret), and `S` (cumulative strategy), defaults `alpha = 0.1`,
`gamma = 0.99`, `eps = 0.1`, implementing:

- **Policy (regret matching)**: `σ(s, a) ∝ max(R[s, a], 0)`; uniform when all positive
  regrets are zero.
- **Q update (expected SARSA)**: `Q[s,a] += α · (r + γ·(σ(s')·Q[s',·])·(1−done) − Q[s,a])`
- **Regret accumulation** after each Q update: `R[s, ·] += Q[s, ·] − σ(s)·Q[s, ·]`
- **Average-strategy accumulation**: `S[s, ·] += σ(s, ·)` each time s is acted in;
  average strategy `σ̄(s) = S[s] / S[s].sum()`.

#### Scenario: Unvisited state acts uniformly

- **WHEN** the agent selects an action in a state with no accumulated positive regret
- **THEN** each action has probability 1/2 (before exploration mixing)

### Requirement: Mandatory exploration

Action selection SHALL mix ε uniform-random exploration into the regret-matching policy
(`eps = 0.1` default; ε > 0 REQUIRED, and greedy evaluation/replay uses ε = 0). This is
load-bearing, not a tuning nicety: with ε = 0 the live prototype flatlined at ~5-step
survival over 3,000 episodes because negative-regret actions get probability 0, are never
sampled, and their Q never updates.

#### Scenario: Negative-regret action still gets sampled

- **WHEN** `R[s, flap] < 0 < R[s, glide]` so the regret-matching policy puts probability
  0 on flap
- **THEN** over repeated visits to s the agent still selects flap with probability ε/2
