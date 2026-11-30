# Training references

Source-backed reading notes and proposed experiments for our from-scratch models.
External results are attributed to their authors; proposals are not measured
results or changes to the agreed training plan.

- [Floodgates: self-speculative multi-token drafting for looped models — 2026-11-30](floodgates-2026-11-30.md):
  single-loop LoRA mask-token drafting over the deep prefix cache (`arXiv:2611.33896`),
  elastic drafting and adaptive batched verification, compared against our looped 720M
  hybrid plan and our DFlash drafter study.
- [Thinking Machines Inkling 2 Mini — 2026-11-21](thinking-machines-inkling2-mini-2026-11-21.md):
  a fixed three-pass looped MoE (6 / 12 / 6, closed-gate loop entry), its reported
  per-pass and monitorability findings, and a comparison with our looped hybrid and
  its conversion-test null result.
- [Marin 535B-A23B architecture — 2026-11-11](marin-535b-architecture-2026-11-11.md):
  a decision log of Open Athena's architecture choices with the stated reasoning and
  driver (quality, MFU, memory, stability, deadline) for each, what transfers to our
  hybrid model, and a proposed four-arm ablation.
- [Thinking Machines Inkling 2 Small — 2026-11-07](thinking-machines-inkling2-2026-11-07.md):
  native NVFP4 on Blackwell, what transfers to H100 FP8, and a matched KDA precision comparison.
- [SFT task vectors after RL — 2026-11-05](sft-task-vectors-2026-11-05.md):
  task arithmetic, limits of dataset attribution, and checkpoint/grader evaluation lessons.
- [Ricursive Ripple — 2026-11-05](ricursive-ripple-2026-11-05.md):
  source-backed lessons for our KDA model, data curriculum and reasoning training.
- [Looped LMs: Dory1.0-4B and Elastic Latent Recurrence — 2026-11-03](looped-lms-2026-11-03.md):
  NVIDIA's looped 4B models (Dory's nGPT design from its weights and vLLM code; ELR's
  adaptive-delta update, mixed-depth training and last-loop KV cache) against our
  hybrid, 124M and phone-inference experience; the implementation plan is
  [LOOPED_LM.md](../plans/LOOPED_LM.md).
- [Reasoning training below 1B — 2026-11-04](reasoning-training-2026-11-04.md):
  small-model distillation versus RL, required pipeline changes, and NVIDIA code/math data candidates.
- [Open-model size frontier — 2026-11-01](open-model-frontier-2026-11-01.md):
  published scores of 2025–2026 open models against parameter count, agentic
  results (SWE-bench, Terminal-Bench) down to sub-1B, and same-paper before/after
  agentic training pairs; the dataset and page are on HF.
- [N-gram hints on the hybrid model — 2026-10-29](n-gram-hints-2026-10-29.md):
  a measured two-arm pilot of the NanoGPT speedrun's n-gram hints; the gain is mostly
  retrieval of text that recurs in the training split.
- [Mirendil Fern 0.1 and 10M-token context — 2026-10-26](mirendil-fern-2026-10-26.md):
  context-length BPB, RULER to 10M and agentic benchmarks, with a proposed
  byte-windowed context-length evaluation for our models.
- [StableReinforce is Reinforce + Score Centering — 2026-10-25](stable-reinforce-2026-10-25.md):
  Martin Marek's gradient-recovery reverse-engineering of Tinker's off-policy RL loss,
  and the Score Centering correction for training–inference mismatch.
- [KV cache, step by step](kv-cache.md): causal attention with a KV cache in the
  10M model, illustrated by prefill and decode passes over "hello".
- [Kimi Delta Attention, step by step](kda.md): the KDA recurrence of the hybrid
  model on a toy head, mapped to the lines of `hybrid/kda.py` and its tests; its
  relation to Mamba, Mamba-2 and Gated DeltaNet; and the short convolution.
- [A fix for softmax and cross-entropy — 2026-10-24](softmax-fix-2026-10-24.md):
  Softmax Collapse/Cancellation (Barron et al.), a tested PyTorch port in
  `trainer/stable_softmax.py`, and the CUDA kernel our trainer now uses for its loss.
- [Smallest useful model and pretraining data — 2026-10-23](pretraining-data-2026-10-23.md):
  size and token evidence for useful small models; recent web, code and synthetic
  datasets; data-constrained mixing; and a proposed
  matched data ablation after the failed 124M runs.
- [Mirendil, Recursive and Flapping Airplanes — 2026-10-21](lab-training-2026-10-21.md):
  agent-assisted research, data efficiency and hardware-aware model development.
- [Older megakernel results](megakernels-2025.md): ThunderMLA, batch-one Llama-1B
  and eight-H100 Llama-70B; benchmark scope, ablations and pinned code references.
