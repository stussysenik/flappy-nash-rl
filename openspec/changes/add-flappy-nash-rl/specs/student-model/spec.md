# student-model

## ADDED Requirements

### Requirement: Neural distillation of the average strategy (optional phase, GPU-aware)

The system SHALL distill the bird's tabular average strategy σ̄ into a small torch MLP
(default: 3 → 64 → 64 → 2, inputs = raw continuous observation `(dx, dy, v)` normalized,
softmax output) trained with cross-entropy against σ̄ over all visited states (inputs
sampled from each bucket's continuous range). Training SHALL use CUDA when
`torch.cuda.is_available()` (Blackwell on molab) and degrade to CPU without code changes.
This phase is OPTIONAL and gated on phases 1–2 acceptance; it SHALL NOT be started before
the tabular acceptance criteria are met.

#### Scenario: Fidelity to the teacher

- **WHEN** distillation completes
- **THEN** the student's argmax action matches the tabular σ̄ argmax on ≥ 95% of visited
  states, and a 200-episode greedy evaluation shows student mean survival ≥ 90% of the
  tabular agent's

#### Scenario: GPU used when present

- **WHEN** run on a CUDA-capable molab sandbox
- **THEN** model and batches are on the CUDA device and the notebook prints the device
  name; on CPU-only sandboxes the same cells run unmodified
