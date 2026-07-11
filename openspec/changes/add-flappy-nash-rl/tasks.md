# Tasks

## 1. Environment (spec: flappy-env)

- [ ] 1.1 Implement `FlappyEnv` with the exact constants and dynamics from the spec
      (start from `reference/notebook-cells-draft.py`, which ran live — but apply
      `FLAP_V = -3.0`, the draft's −6 is the known-bad value)
- [ ] 1.2 Verify: glide-only episode dies ≤ 9 steps; same-seed determinism; a scripted
      hover (flap whenever v ≥ 3) survives ≥ 100 steps

## 2. Agent (spec: regret-agent)

- [ ] 2.1 Implement `discretize` and the regret agent (Q, R, S tables; regret-matching
      policy; expected-SARSA update; ε-exploration; average strategy)
- [ ] 2.2 Verify: unvisited state → uniform policy; with ε = 0.1 a zero-probability
      action is still sampled; unit-check the regret update on a hand-computed example

## 3. Notebook: training + telemetry (spec: training-and-telemetry)

- [ ] 3.1 Build the marimo notebook: imports, title, env, discretize, agent, UI
      (slider + run button + `mo.state`), training cell, learning-curve cell
- [ ] 3.2 Build greedy-replay frame recording and the side-by-side dashboard
      (game left; σ bars, R⁺ bars, altitude trace right; scrub slider + refresh autoplay)
- [ ] 3.3 TRAIN IT: run ≤ 20k episodes from fresh; print first-200 vs last-200 mean
      survival and best greedy pipes; iterate on alpha/eps/episodes/buckets until
      late ≥ 10× early AND best greedy replay ≥ 3 pipes. Commit the notebook and paste
      the numbers into the PR/commit message
- [ ] 3.4 Watch the replay end-to-end: flap frames show flap-dominant policy bars;
      autoplay advances; scrubbing works

## 4. Self-play (spec: adversarial-selfplay)

- [ ] 4.1 Add the adversary (reuse the agent class; 5 gap options; zero-sum rewards) and
      wire gap selection into pipe spawning
- [ ] 4.2 Self-play training loop + exploitability-proxy evaluation rounds; plot the
      proxy curve; verify it decreases and average strategies stabilize (< 0.05)
- [ ] 4.3 Dashboard: side-by-side replay under adversarial σ̄ vs random pipes

## 5. Student model (spec: student-model) — only after 3.3 and 4.2 pass

- [ ] 5.1 Distill σ̄ into the MLP; train on CUDA when available, CPU otherwise
- [ ] 5.2 Verify: ≥ 95% argmax fidelity on visited states; ≥ 90% of tabular survival
      over 200 greedy episodes; device name printed

## 6. Wrap-up

- [ ] 6.1 README with a dashboard screenshot/GIF and the verified numbers
- [ ] 6.2 `openspec archive add-flappy-nash-rl` after deploy/merge
