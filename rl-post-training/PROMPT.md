# GRPO RL Post-Training — End-to-End Execution Prompt

Copy this entire block into a fresh Claude Code session on a **GPU machine** (Lightning.ai A100 recommended, T4 acceptable).

---

```
## Context

You are executing a from-scratch implementation of GRPO (Group Relative Policy Optimization)
to RL-fine-tune Qwen2.5-0.5B-Instruct on mathematical reasoning. GRPO is the algorithm
behind DeepSeek-R1: it eliminates the critic/value network from PPO by computing advantages
relative to a group of sampled completions for each prompt.

The code is complete and lives at:
  Repository: https://github.com/suryaakella/yc-biohack.git
  Branch: claude/learn-rl-post-training-RTnuX
  Directory: rl-post-training/

## Theory (what the algorithm actually does)

Standard RLHF uses PPO with a learned value function V(s) to estimate advantages:
  A_t = R_t - V(s_t)

GRPO removes V entirely. Instead, for each prompt x:
  1. Sample G completions {y_1, ..., y_G} from the current policy π_θ
  2. Score each with a reward function: r_i = R(x, y_i)
  3. Compute group-relative advantage: A_i = (r_i - mean(r)) / std(r)
  4. Update π_θ with clipped surrogate objective + KL penalty against frozen π_ref

The loss function:
  L(θ) = -E[ min(ρ·A, clip(ρ, 1-ε, 1+ε)·A) ] + β · KL(π_θ || π_ref)

Where ρ = π_θ(y|x) / π_old(y|x) is the importance sampling ratio.

Key insight: when all G completions get the same reward (all correct or all wrong),
std(r) ≈ 0, advantages are zero, and we skip the update. The model only learns from
prompts where SOME completions are right and SOME are wrong — the contrast is the signal.

## Dataset architecture

Source: HuggingFace Hub (auto-downloaded on first run)

| Dataset | HF Path | Split | Size | Role |
|---------|---------|-------|------|------|
| GSM8K | openai/gsm8k | train | 6,973 | RL training (after carving val) |
| GSM8K | openai/gsm8k | train (carved) | 500 | Validation (overfitting detection) |
| GSM8K | openai/gsm8k | test | 1,319 | In-distribution evaluation |
| MATH | hendrycks/competition_math | test | 5,000 | Out-of-distribution evaluation |

GSM8K = grade-school math (arithmetic, word problems). Answers are integers after "####".
MATH = competition math (AMC/AIME level). Answers in \boxed{...}. Much harder.

We train on GSM8K. We evaluate on both GSM8K test AND MATH test.
If accuracy improves only on GSM8K but not MATH → the model memorized patterns, not reasoning.
If accuracy improves on both → genuine reasoning capability improved.

## Reward function design

This is a VERIFIABLE reward — no learned reward model:
  - Parse model output for "#### <number>" or "the answer is <number>" or last number
  - Normalize (strip commas, handle negatives)
  - Compare to gold: exact match → 1.0, else → 0.0

Binary reward is intentional. The learning signal comes from the GROUP CONTRAST
(some completions right, some wrong), not from reward granularity.

## Regularization stack (3 layers preventing collapse)

1. KL PENALTY (β=0.04): Penalizes divergence from frozen reference model π_ref.
   This is the primary defense against reward hacking and catastrophic forgetting.
   The reference model is a deepcopy of the initial weights, never updated.

2. CLIPPED SURROGATE (ε=0.2): Bounds the policy ratio to [0.8, 1.2], preventing
   any single update from making a large change. Same mechanism as PPO.

3. LOW LR (1e-6) + GRADIENT CLIPPING (max_norm=1.0) + COSINE DECAY:
   Conservative optimization. RL fine-tuning is inherently unstable; small steps
   with decaying LR keep training in the trust region.

## File-by-file specification

config.py — Hyperparameters
  model_name = "Qwen/Qwen2.5-0.5B-Instruct"
  group_size = 8 (completions per prompt)
  clip_epsilon = 0.2, kl_coeff = 0.04
  lr = 1e-6, batch_size = 4 (effective batch = 4 prompts × 8 completions = 32)
  gradient_accumulation_steps = 4 (effective batch for optimizer = 16 prompts)
  num_epochs = 2, max_new_tokens = 512

data.py — Dataset loading
  load_gsm8k(split) — loads from HF, formats as {prompt, gold_answer, question}
  load_gsm8k_with_val(val_size=500) — carves validation from train, deterministic seed=42
  load_math(split, num_samples) — loads MATH for OOD eval
  extract_gold_answer() — parses "#### <number>" from GSM8K
  extract_math_answer() — parses "\boxed{...}" from MATH

reward.py — Verifiable reward
  extract_model_answer(text) — tries #### pattern, "the answer is" pattern, last-number fallback
  compute_reward(output, gold) — returns 1.0 or 0.0

model.py — Model management
  load_model_and_tokenizer() — loads in bfloat16 with device_map="auto"
  create_reference_model() — deepcopy + freeze all params + eval mode
  generate_completions() — samples G completions per prompt, returns text + token IDs

grpo.py — Core algorithm (DO NOT MODIFY unless there is a real bug)
  compute_group_advantages(rewards) — (r - mean) / (std + eps), returns zeros if std < 1e-8
  compute_log_probs(model, input_ids, prompt_length) — sum of token-level log probs for generated tokens
  compute_kl_divergence(policy, ref, input_ids, prompt_length) — per-sample KL
  grpo_loss() — clipped surrogate + KL penalty, returns loss + metrics dict

train.py — Training loop
  Loads model + ref model → loads GSM8K with val split → baseline val eval →
  for each epoch: shuffle data → for each batch: generate → score → advantage → loss → backprop →
  every 100 steps: checkpoint + val eval + best-model tracking + overfitting warnings

evaluate.py — Evaluation
  Greedy decoding (do_sample=False) on GSM8K test and optionally MATH
  --full flag enables dual-benchmark eval with generalization ratio

## YOUR TASK — Execute the full pipeline

### Phase 1: Environment Setup

git clone https://github.com/suryaakella/yc-biohack.git
cd yc-biohack/rl-post-training
git checkout claude/learn-rl-post-training-RTnuX
pip install -r requirements.txt

Verify GPU:
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')"

Expected: CUDA: True, GPU: NVIDIA A100 (or T4), VRAM: 40-80 GB (or 16 GB)

### Phase 2: Smoke Test (catch bugs before burning GPU hours)

Temporarily edit config.py:
  num_epochs = 1
  batch_size = 2

Run: python train.py

Let it run for ~20-30 steps. Watch for:
  - OOM errors → reduce batch_size to 1 or group_size to 4
  - Import errors → pip install missing packages
  - CUDA errors → check torch/CUDA version compatibility
  - NaN in loss → likely a numerical issue in log_probs computation, investigate

If it runs clean for 20+ steps: restore config.py to num_epochs=2, batch_size=4.
If on T4 with 16GB VRAM and you get OOM: keep batch_size=2, set group_size=4.

### Phase 3: Baseline Evaluation (measure before training)

python evaluate.py --num_samples 200

Record the baseline GSM8K accuracy. Expected: ~15-25% for Qwen2.5-0.5B-Instruct.
This is our control. GRPO must beat this number to be considered successful.

### Phase 4: Full GRPO Training

python train.py

This is the main run. Monitor the logged metrics:

HEALTHY training trajectory:
  Step 10:   Reward: 0.03  KL: 0.01  Loss: -0.001
  Step 100:  Reward: 0.10  KL: 0.30  Loss: -0.015   Val: 22%
  Step 200:  Reward: 0.18  KL: 0.80  Loss: -0.025   Val: 30%  ← New best
  Step 500:  Reward: 0.25  KL: 1.50  Loss: -0.030   Val: 38%  ← New best
  Step 1000: Reward: 0.30  KL: 2.50  Loss: -0.028   Val: 42%  ← New best

UNHEALTHY — intervene if you see:
  - KL > 10:     Model is reward-hacking. Increase kl_coeff to 0.1 in config.py and restart
  - Reward flat after 300+ steps: Model isn't learning. Try temperature=0.8 or 0.9
  - Val accuracy drops >5% from best: Overfitting. Stop training, use best checkpoint
  - Loss is NaN: Numerical instability. Reduce lr to 5e-7, check for inf in log_probs
  - Reward jumps to 0.8+ quickly: Suspicious. Check if reward function is broken

Runtime estimates:
  A100 80GB: ~2-3 hours
  A100 40GB: ~3-4 hours  
  T4 16GB:   ~8-12 hours (with reduced batch_size)
  H100:      ~1.5-2 hours

The bottleneck is generation (8 × 512 tokens per prompt), not gradient computation.

### Phase 5: Evaluate Trained Model

# In-distribution (GSM8K test)
python evaluate.py --checkpoint ./checkpoints/best --num_samples 500

# Full benchmark (GSM8K + MATH out-of-distribution)
python evaluate.py --checkpoint ./checkpoints/best --full --num_samples 500

### Phase 6: Analyze and Report

Produce a summary table:

| Metric | Base Model | GRPO-Trained | Delta |
|--------|-----------|-------------|-------|
| GSM8K test accuracy | ?% | ?% | +?% |
| MATH accuracy (OOD) | ?% | ?% | +?% |
| KL divergence | 0.0 | ? | — |
| Generalization ratio | — | ? | — |

Expected results for Qwen2.5-0.5B after GRPO on GSM8K:
  GSM8K: ~15-20% → ~35-45% (2x+ improvement)
  MATH:  ~3-5%   → ~5-15%  (some generalization, proves reasoning improved)
  KL:    < 5.0   (model stayed close to reference)
  Generalization ratio (MATH/GSM8K): 0.15-0.35

Interpretation:
  - Generalization ratio > 0.3: Good. Reasoning genuinely improved.
  - Generalization ratio < 0.15: Model overfitted to GSM8K-style arithmetic.
  - KL > 10: Model reward-hacked. Results may not be trustworthy.

## Troubleshooting decision tree

Problem: OOM
  → T4: batch_size=2, group_size=4
  → A100 40GB: batch_size=2
  → Still OOM: set max_new_tokens=256

Problem: Training stuck (reward not improving)
  → Check: is the base model generating ANY correct answers? Run evaluate.py first
  → If base acc < 5%: model too weak, try Qwen2.5-1.5B-Instruct instead
  → If base acc > 10%: increase temperature to 0.8-0.9 for more exploration
  → Check: are advantages always zero? That means all 8 completions get same reward
    → Increase group_size to 16 for more diversity

Problem: KL exploding
  → Increase kl_coeff: 0.04 → 0.1 → 0.2
  → Reduce learning_rate: 1e-6 → 5e-7

Problem: Val accuracy diverging from train reward
  → Classic overfitting. Stop training. Use checkpoints/best.
  → This is expected behavior — the val eval catches it.

## What NOT to do

- Do NOT modify grpo.py unless you find an actual bug (wrong tensor shapes, NaN sources)
- Do NOT skip the smoke test — a bug at step 500 wastes hours
- Do NOT evaluate on train data — that's meaningless for RL
- Do NOT increase lr above 5e-6 — RL fine-tuning is fragile
- Do NOT remove the KL penalty — the model WILL reward-hack without it
- Do NOT train for more than 3 epochs — diminishing returns, overfitting risk
```
