"""Evaluate a GRPO-trained model on GSM8K test set.

Usage:
    python evaluate.py                          # Evaluate base model
    python evaluate.py --checkpoint ./checkpoints/final  # Evaluate trained model
"""

import argparse
import torch
from tqdm import tqdm

from config import GRPOConfig
from data import load_gsm8k
from model import load_model_and_tokenizer
from reward import compute_reward, extract_model_answer


def evaluate(model, tokenizer, test_data: list[dict], max_new_tokens: int = 512):
    """Run greedy evaluation on test set."""
    model.eval()
    correct = 0
    total = 0
    examples = []

    for item in tqdm(test_data, desc="Evaluating"):
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=1.0,
                do_sample=False,  # Greedy decoding for eval
                pad_token_id=tokenizer.pad_token_id,
            )

        prompt_len = inputs["input_ids"].shape[1]
        generated = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)

        reward = compute_reward(generated, item["gold_answer"])
        correct += int(reward)
        total += 1

        if total <= 5 or (reward == 0 and total <= 20):
            predicted = extract_model_answer(generated)
            examples.append({
                "question": item["question"],
                "gold": item["gold_answer"],
                "predicted": predicted,
                "correct": bool(reward),
                "output": generated[:200],
            })

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, correct, total, examples


def main():
    parser = argparse.ArgumentParser(description="Evaluate GRPO model on GSM8K")
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to trained checkpoint (default: evaluate base model)"
    )
    parser.add_argument(
        "--num_samples", type=int, default=None,
        help="Number of test samples (default: use config.eval_samples)"
    )
    args = parser.parse_args()

    config = GRPOConfig()
    model_name = args.checkpoint or config.model_name
    num_samples = args.num_samples or config.eval_samples

    print(f"=== Evaluating: {model_name} ===")
    print(f"Test samples: {num_samples}")

    model, tokenizer = load_model_and_tokenizer(model_name)

    test_data = load_gsm8k("test")[:num_samples]

    accuracy, correct, total, examples = evaluate(
        model, tokenizer, test_data, config.max_new_tokens
    )

    print(f"\n{'='*50}")
    print(f"Results: {correct}/{total} correct ({accuracy:.1%})")
    print(f"{'='*50}")

    if examples:
        print("\nSample predictions:")
        for ex in examples[:5]:
            status = "CORRECT" if ex["correct"] else "WRONG"
            print(f"\n[{status}] Q: {ex['question'][:80]}...")
            print(f"  Gold: {ex['gold']} | Predicted: {ex['predicted']}")
            print(f"  Output: {ex['output'][:100]}...")


if __name__ == "__main__":
    main()
