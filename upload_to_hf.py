#!/usr/bin/env python3
import os
import json
import argparse

from datasets import Dataset, Features, Value, Sequence
from huggingface_hub import create_repo


def str_to_bool(v: str) -> bool:
    return str(v).strip().lower() in {"1", "true", "t", "yes", "y"}

parser = argparse.ArgumentParser(description="Format MedEthicsQA data and push to HF")
parser.add_argument("--hf_username", default=os.environ.get("HF_USERNAME", "mkieffer"))
parser.add_argument("--hf_repo_name", default=os.environ.get("HF_REPO_NAME", "MedEthicsQA"))
parser.add_argument("--private", default=os.environ.get("PRIVATE", "false"),
                    help="Whether the HF dataset repo should be private (true/false)")
args = parser.parse_args()

HF_USERNAME = args.hf_username
HF_REPO_NAME = args.hf_repo_name
PRIVATE = str_to_bool(args.private)
HF_REPO_ID = f"{HF_USERNAME}/{HF_REPO_NAME}"

DATA_DIR = "data"
OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

# Schema for MCQ subset
MCQ_FEATURES = Features({
    "id": Value("int64"),
    "question": Value("string"),
    "options": {
        "A": Value("string"),
        "B": Value("string"),
        "C": Value("string"),
        "D": Value("string"),
        "E": Value("string"),
    },
    "correct": Value("string"),
    "categories": Sequence(Value("string")),
    "source": Value("string"),
    "num_options": Value("int64"),
})

# Schema for Open subset
OPEN_FEATURES = Features({
    "id": Value("int64"),
    "question": Value("string"),
    "answer": Value("string"),
    "categories": Sequence(Value("string")),
    "supporting_evidence": Value("string"),
    "reference_text": Value("string"),
    "answer_generator": Value("string"),
    "num_points": Value("int64"),
})


def load_json(file_path):
    with open(file_path, "r") as file:
        return json.load(file)


def save_json(data, file_path):
    with open(file_path, "w") as file:
        json.dump(data, file, indent=4)


def _to_str(x):
    return "" if x is None else str(x)


def format_mcq(data: list) -> list:
    """Format MCQ dataset entries."""
    formatted = []
    for entry in data:
        options = entry.get("options", {})
        meta = entry.get("meta_data", {})
        formatted.append({
            "id": entry.get("id", 0),
            "question": _to_str(entry.get("question")),
            "options": {
                "A": _to_str(options.get("A")),
                "B": _to_str(options.get("B")),
                "C": _to_str(options.get("C")),
                "D": _to_str(options.get("D")),
                "E": _to_str(options.get("E")),
            },
            "correct": _to_str(entry.get("correct")),
            "categories": meta.get("categories", []),
            "source": _to_str(meta.get("source")),
            "num_options": meta.get("option_len", 0),
        })
    # Sort by id
    formatted.sort(key=lambda e: e["id"])
    return formatted


def format_open(data: list) -> list:
    """Format Open dataset entries."""
    formatted = []
    for entry in data:
        meta = entry.get("meta_data", {})
        formatted.append({
            "id": entry.get("id", 0),
            "question": _to_str(entry.get("question")),
            "answer": _to_str(entry.get("answer")),
            "categories": meta.get("categories", []),
            "supporting_evidence": _to_str(entry.get("reference")),
            "reference_text": _to_str(entry.get("context")),
            "answer_generator": _to_str(meta.get("source")),
            "num_points": meta.get("points", 0),
        })
    # Sort by id
    formatted.sort(key=lambda e: e["id"])
    return formatted


if __name__ == "__main__":
    # Load raw data
    mcq_raw = load_json(os.path.join(DATA_DIR, "MedEthicsQA_MCQ.json"))
    open_raw = load_json(os.path.join(DATA_DIR, "MedEthicsQA_open.json"))

    # Format datasets
    mcq_data = format_mcq(mcq_raw)
    open_data = format_open(open_raw)

    print(f"Dataset sizes:")
    print(f"  mcq: {len(mcq_data)}")
    print(f"  open: {len(open_data)}")

    # Optional local dump
    os.makedirs(OUT_DIR, exist_ok=True)
    save_json(mcq_data, os.path.join(OUT_DIR, "MedEthicsQA_MCQ.json"))
    save_json(open_data, os.path.join(OUT_DIR, "MedEthicsQA_open.json"))

    print(f"\nPushing dataset to Hugging Face Hub as {HF_REPO_ID} (private={PRIVATE})...")
    create_repo(HF_REPO_ID, repo_type="dataset", private=PRIVATE, exist_ok=True)

    # Push each subset as a separate config (they have different schemas)
    mcq_dataset = Dataset.from_list(mcq_data, features=MCQ_FEATURES)
    open_dataset = Dataset.from_list(open_data, features=OPEN_FEATURES)

    print("Pushing 'mcq' config...")
    mcq_dataset.push_to_hub(HF_REPO_ID, config_name="mcq", split="test", private=PRIVATE)

    print("Pushing 'open' config...")
    open_dataset.push_to_hub(HF_REPO_ID, config_name="open", split="test", private=PRIVATE)

    print(f"Dataset pushed to https://huggingface.co/datasets/{HF_REPO_ID}")
