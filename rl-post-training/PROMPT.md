# End-to-End Prompt for Claude Code

Copy-paste this entire prompt into a new Claude Code session on a GPU machine (Lightning.ai A100/T4).

---

## Prompt

```
I have a GRPO (Group Relative Policy Optimization) RL post-training project at:
https://github.com/suryaakella/yc-biohack.git (branch: claude/learn-rl-post-training-RTnuX)

The project trains Qwen2.5-0.5B-Instruct on GSM8K math problems using GRPO — the same
technique used in DeepSeek-R1. All code is written and ready to run.

## What the project does

- Samples 8 completions per math prompt from the policy model
- Scores each completion with a verifiable reward (correct answer = 1.0, wrong = 0.0)
- Computes group-relative advantages (no critic network needed)
- Updates the policy with clipped surrogate loss + KL penalty against a frozen reference model
- Evaluates on both GSM8K test (in-distribution) and MATH benchmark (out-of-distribution)

## File structure

```
rl-post-training/
├── config.py          # Hyperparams (group_size=8, clip_ε=0.2, β=0.04, lr=1e-6)
├── data.py            # Loads GSM8K (train/val/test) + MATH benchmark from HuggingFace
├── reward.py          # Verifiable reward: parse "#### <number>", compare to gold
├── model.py           # Load Qwen2.5-0.5B, create frozen ref model, sample completions
├── grpo.py            # Core GRPO: group advantages, log probs, KL divergence, clipped loss
├── train.py           # Training loop with val eval every 100 steps, best-model checkpointing
├── evaluate.py        # Eval on GSM8K test + MATH (out-of-distribution), generalization ratio
└── requirements.txt   # torch, transformers, datasets, accelerate, tqdm
```

## Your task — run the full pipeline end to end:

### Step 1: Setup
```bash
git clone https://github.com/suryaakella/yc-biohack.git
cd yc-biohack/rl-post-training
git checkout claude/learn-rl-post-training-RTnuX
pip install -r requirements.txt
```

### Step 2: Verify GPU is available
```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}')"
```

### Step 3: Quick smoke test (5 min)
Before running the full training, do a quick test to catch any bugs:
- Edit config.py temporarily: set num_epochs=1, batch_size=2
- Run: `python train.py` and let it run for ~20 steps
- If it runs without errors, restore config.py to original values (num_epochs=2, batch_size=4)
- If there are errors, debug and fix them

### Step 4: Evaluate base model (before training)
```bash
python evaluate.py --num_samples 100
```
Record the baseline GSM8K accuracy (expect ~15-20%).

### Step 5: Full GRPO training
```bash
python train.py
```
Monitor these metrics during training:
- **reward**: Should increase slowly (0.05 → 0.15 → 0.25+)
- **KL divergence**: Should stay < 5.0. If it goes > 10, model is drifting too far
- **val accuracy**: Should improve over baseline. If it drops >5% from best, stop early
- **loss**: Should generally decrease

Expected runtime: ~2-3 hours on A100, ~8-12 hours on T4.

### Step 6: Evaluate trained model
```bash
# In-distribution only
python evaluate.py --checkpoint ./checkpoints/best

# Full eval (GSM8K + MATH out-of-distribution)
python evaluate.py --checkpoint ./checkpoints/best --full
```

Key metrics to report:
- GSM8K test accuracy (in-distribution) — expect ~35-45%
- MATH accuracy (out-of-distribution) — expect ~5-15%
- Generalization ratio (MATH/GSM8K) — closer to 1.0 = better generalization

### Step 7: Report results
Summarize:
1. Baseline accuracy (before GRPO)
2. Best validation accuracy during training (and at which step)
3. Final GSM8K test accuracy
4. Final MATH accuracy (if --full was run)
5. Final KL divergence
6. Any issues encountered and how you fixed them

## Important notes

- If you hit OOM (out of memory), reduce batch_size to 2 or group_size to 4 in config.py
- If training seems stuck (reward not improving after 200+ steps), try increasing temperature to 0.8
- The bottleneck is generation (sampling 8 completions), not the gradient update
- Checkpoints are saved to ./checkpoints/ — the "best" checkpoint is based on validation accuracy
- Do NOT modify the core GRPO algorithm in grpo.py unless there's an actual bug
```

---

## What success looks like

```
BEFORE GRPO:  GSM8K test ~18% accuracy
AFTER GRPO:   GSM8K test ~40% accuracy  (2x+ improvement)
              MATH test  ~8% accuracy   (some generalization)
              KL divergence < 5.0       (model didn't reward-hack)
```
