# flappy-env

## ADDED Requirements

### Requirement: Minimal grid-unit Flappy Bird environment

The system SHALL provide a `FlappyEnv` class implementing Flappy Bird in continuous grid
units with the bird fixed at x = 0 and the world scrolling left, using only numpy, with
these exact constants:

- `GRAVITY = 1.0` (added to velocity each step; +y is down-screen, ground at `WORLD_H`)
- `FLAP_V = -3.0` (flap sets velocity to this; NOT −6 — see design.md, a −6 impulse is
  near-lethal and empirically blocks learning)
- `PIPE_SPEED = 1.0`, `PIPE_SPACING = 26.0`, `GAP_HALF = 6.0`, `WORLD_H = 40.0`,
  `PIPE_W = 1.0` (pipe half-width)

Dynamics per `step(flap)`: velocity update (`FLAP_V` if flap else `v + GRAVITY`), then
`y += v`, then all pipes shift left by `PIPE_SPEED`. When the lead pipe passes
`x < -2·PIPE_W` it is removed, a new pipe is appended at `last_x + PIPE_SPACING` with gap
center drawn uniformly from `[GAP_HALF + 2, WORLD_H − GAP_HALF − 2]`, and `score`
increments by 1.

#### Scenario: Constructing and resetting

- **WHEN** `FlappyEnv(seed)` is constructed or `reset()` is called
- **THEN** the bird is at `y = WORLD_H / 2` with `v = 0`, two pipes exist at x = 20 and
  x = 20 + `PIPE_SPACING` with independently random gap centers, `score = 0`, and the
  observation is returned

#### Scenario: Deterministic under seed

- **WHEN** two `FlappyEnv` instances are created with the same seed and stepped with the
  same action sequence
- **THEN** their observations, rewards, and termination flags are identical

### Requirement: Observation, reward, and termination

`obs()` SHALL return the tuple `(pipe_dx, y − gap_center_y, v)` where the reference pipe
is the nearest pipe with `x >= −PIPE_W`. `step(flap)` SHALL return
`(obs, reward, done)` with reward `1.0` per surviving step and `0.0` on the terminal
step. The episode SHALL terminate when `y <= 0` (ceiling), `y >= WORLD_H` (ground), or
`|pipe_x| <= PIPE_W` while `|y − gap_center| > GAP_HALF` (pipe collision).

#### Scenario: Gliding from rest is fatal in ~9 steps

- **WHEN** an agent never flaps from a fresh reset
- **THEN** velocity increases by 1 each step and the episode terminates at the ground
  within 9 steps with total reward equal to steps survived

#### Scenario: Passing a pipe scores

- **WHEN** the bird's y stays within `gap_center ± GAP_HALF` while a pipe crosses
  `|x| <= PIPE_W`, and the pipe subsequently scrolls past `x < −2·PIPE_W`
- **THEN** the episode does not terminate from that pipe and `score` increments by 1
