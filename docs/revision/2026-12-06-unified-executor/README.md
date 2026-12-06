# Unified-executor E2E & Lever Experiments (2026-12-06)

Follow-up to the 12-05 reviewer audit. Three experiments close audit items 1+2
(unified execution protocol on a mature executor) and complete the lever table.

## 1. Llama-pair A100 gate sweep — survivor identity is deployment-dependent

`experiments/online_gate_sweep_llama.py` → `experiments/results/gate_sweep_llama.json`

| pair | killed | only survivor |
|---|---|---|
| Qwen2.5-7B/0.5B (12-03 sweep) | 9/10 | lcc |
| Llama-3.1-8B/3.2-1B (this sweep) | 9/10 | **repobench-p** |

The same profile flips between survivor and killed when the model pair changes
under the same deployment. Which profile survives is a function of
(deployment × model pair), not of the profile alone. Strongest direct evidence
for the per-deployment calibration thesis.

## 2. INT4 draft lever measured NEGATIVE

`experiments/int4_draft_test.py` → `experiments/results/int4_lever.json`

- γ_int4 = **1.13 > 1** (bnb 4-bit dequant overhead 22.8 ms/token exceeds the
  target's single-token forward 20.1 ms)
- μ_int4 = 3.22 / 3.54 (repobench-p / multifieldqa); μ\*(int4, k=4) = 6.33 → infeasible

Lever table now fully measured: distillation (μ lever) no-op; INT4 (γ lever)
backfires; the only effective path to γ→0 is draft-free candidates
(corroborated by the vLLM n-gram 1.163× positive result already in the paper).

## 3. Unified-protocol E2E via HF assisted generation

`experiments/unified_e2e.py` → `experiments/results/unified_e2e_llama_lcc.json`

Executor: HF assisted generation (mature executor), k=4 constant schedule,
greedy, A100, clean GPU, lcc profile, 20 requests.

| metric | value |
|---|---|
| speedup (ratio of medians) | **0.939×** |
| speedup (per-request median) | **1.011×** (range 0.625–1.464) |
| token-level lossless vs AR | **19/20** (1 divergence, same deployment) |
| alignment re-prefills (bug workaround) | 124 |

### transformers 5.15 candidate-cache alignment bug (found & patched)

`AssistedCandidateGenerator.get_candidates` crops the draft KV by only 1 token
per round. When exactly k−1 candidates are accepted (no bonus token), the main
sequence length equals the draft cache length → the next round prefills
0 tokens → `RuntimeError: cannot reshape tensor of 0 elements into shape
[1, 0, -1, 64]`. Deterministic on code prompts (whitespace-run candidates hit
k−1 acceptance often); synthetic prompts rarely trigger it.

Patch (embedded in `unified_e2e.py`): when the draft cache covers the full
input, drop the cache and do a full re-prefill next round — correct by
construction, ~93 ms/request overhead, disclosed here.

### Decomposition: why 1.13× predicted became 0.94× measured

`experiments/hf_calib.py` → `experiments/results/hf_calib_summary.json`

- per-STEP costs are executor-independent: draft 10.3 ms (HF) vs 10.2 ms
  (custom engine); target 19.9 ms vs 20 ms
- the criterion margin (1.13× from custom-engine constants) is consumed by
  per-ROUND executor constants: 124 re-prefills (~3% wall clock) plus
  per-round candidate-management overhead
- conclusion: μ > μ\* is necessary, not sufficient — sufficiency requires
  calibrating the constants **on the actual execution stack**. Transferring
  constants across execution paths over-predicts. This is the paper's
  per-deployment-calibration thesis demonstrated end-to-end.

### Wording discipline (carry into the manuscript)

- do NOT claim positive end-to-end speedup for the Llama pair; the only
  positive signal remains the vLLM n-gram 1.163× third-party path
- 29 audits of zero mismatches ≠ zero-risk guarantee (ε = 0.10 gate setting)
- lossless 19/20 under the SAME deployment with a mature executor is
  additional evidence for §3.5 (implementation-level non-losslessness)
