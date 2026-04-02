"""GSM8K dataset loading and prompt formatting."""

import re
from datasets import load_dataset


PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Show your work, then give the final answer after ####.\n\n"
    "Question: {question}\n\n"
    "Solution:"
)


def extract_gold_answer(answer_text: str) -> str:
    """Extract the final numeric answer from GSM8K answer string.

    GSM8K answers end with '#### <number>'.
    """
    match = re.search(r"####\s*(.+)", answer_text)
    if match:
        return match.group(1).strip().replace(",", "")
    return ""


def load_gsm8k(split: str = "train"):
    """Load GSM8K dataset and format as list of (prompt, gold_answer) tuples."""
    dataset = load_dataset("openai/gsm8k", "main", split=split)

    examples = []
    for item in dataset:
        prompt = PROMPT_TEMPLATE.format(question=item["question"])
        gold = extract_gold_answer(item["answer"])
        examples.append({"prompt": prompt, "gold_answer": gold, "question": item["question"]})

    return examples


def collate_prompts(examples: list[dict], batch_size: int):
    """Yield batches of prompt dicts."""
    for i in range(0, len(examples), batch_size):
        yield examples[i : i + batch_size]
