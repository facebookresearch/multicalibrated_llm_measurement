# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""
Llama 3.3 70B Instruct inference for the CAP Law & Crime classification (SI Section S2).

Classifies political texts as law/crime-related (CAP topic 12) via HuggingFace
Transformers + PyTorch, 4-bit NF4 quantized (single A100 80GB in the paper).
Output: cap_analysis/data/inference_output/llama-70b/full_scores.csv
(columns id, score, token, language, error).

Usage:
    python cap_analysis/llama/inference/llm_inference_logprob.py \
        --input cap_analysis/data/full_sample.csv \
        --output cap_analysis/data/inference_output/llama-70b/full_scores.csv

Extracts log-probabilities for Yes/No tokens to produce a continuous
score in [0, 1] for each document.

Requirements:
    pip install transformers torch accelerate bitsandbytes tqdm

Works on:
    - NVIDIA GPUs (A100, H100, etc.) via CUDA
    - Apple Silicon (CPU fallback, slower)
    - CPU-only machines (slowest)
"""

import argparse
import csv
import math
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tqdm import tqdm


MODEL_ID = "meta-llama/Llama-3.3-70B-Instruct"

PROMPT_TEMPLATE = (
    "The following text is in {language}. "
    "Does it primarily fall under the policy topic "
    "\"Law and Crime\" as defined by the Comparative Agendas Project? "
    "This topic includes: general law, crime, and family issues; law "
    "enforcement agencies including border, customs, and specialized "
    "enforcement agencies; white collar crime, organized crime, "
    "counterfeiting, fraud, cyber-crime, and money laundering; illegal drug "
    "crime and enforcement, criminal penalties for drug crimes, and "
    "international efforts to combat drug trafficking; court administration, "
    "bail, pre-release, fines, and legal representation; prisons, jails, "
    "and parole systems; juvenile crime and justice, and efforts to reduce "
    "juvenile crime and recidivism; child abuse, child pornography, sexual "
    "exploitation of children, and parental kidnapping; family issues, "
    "domestic violence, child welfare, and family law; domestic criminal and "
    "civil codes; crime control, prevention, and impact of crime; and "
    "police and domestic security responses to terrorism. "
    "Respond Yes or No.\n\n"
    "Text: {text}\n\n"
    "Answer:"
)

LANGUAGE_MAP = {
    "danish": "Danish",
    "spanish": "Spanish",
    "dutch": "Dutch",
    "english": "English",
    "da": "Danish",
    "es": "Spanish",
    "nl": "Dutch",
    "en": "English",
}

SAVE_INTERVAL = 1000


def load_model(model_id, use_4bit=True):
    """Load model and tokenizer with optional 4-bit quantization."""
    print(f"Loading model {model_id}...")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Determine device and quantization
    if torch.cuda.is_available():
        device = "cuda"
        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map="auto",
                dtype=torch.float16,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map="auto",
                dtype=torch.float16,
            )
    elif torch.backends.mps.is_available():
        # Apple Silicon — MPS backend, no bitsandbytes support
        device = "mps"
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float16,
        ).to(device)
    else:
        device = "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float32,
        )

    model.eval()
    print(f"  Model loaded on {device} in {time.time() - t0:.1f}s.")
    return model, tokenizer, device


def get_yes_no_token_ids(tokenizer):
    """Find token IDs for 'Yes' and 'No' (and common variants)."""
    yes_candidates = ["Yes", "yes", " Yes", " yes"]
    no_candidates = ["No", "no", " No", " no"]

    yes_ids = set()
    no_ids = set()
    for w in yes_candidates:
        ids = tokenizer.encode(w, add_special_tokens=False)
        if len(ids) == 1:
            yes_ids.add(ids[0])
    for w in no_candidates:
        ids = tokenizer.encode(w, add_special_tokens=False)
        if len(ids) == 1:
            no_ids.add(ids[0])

    if not yes_ids or not no_ids:
        raise ValueError(
            f"Could not find single-token encodings for Yes/No. "
            f"Yes IDs: {yes_ids}, No IDs: {no_ids}"
        )

    return list(yes_ids), list(no_ids)


def compute_score(logits, yes_ids, no_ids):
    """
    Compute P(Yes) / (P(Yes) + P(No)) from the logit vector.

    logits: tensor of shape (vocab_size,) — raw logits for the next token.
    yes_ids: list of token IDs corresponding to "Yes"
    no_ids:  list of token IDs corresponding to "No"

    Returns a float in [0, 1].
    """
    # Convert logits to log-probabilities
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

    yes_logprobs = [log_probs[tid].item() for tid in yes_ids]
    no_logprobs = [log_probs[tid].item() for tid in no_ids]

    yes_lp = max(yes_logprobs)
    no_lp = max(no_logprobs)

    # Numerical stability via logsumexp
    max_lp = max(yes_lp, no_lp)
    p_yes = math.exp(yes_lp - max_lp)
    p_no = math.exp(no_lp - max_lp)

    score = p_yes / (p_yes + p_no)
    return score


def format_prompt(text, language, tokenizer):
    """Format the classification prompt using the chat template."""
    user_message = PROMPT_TEMPLATE.format(language=language, text=text)
    messages = [{"role": "user", "content": user_message}]
    prompt_str = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return prompt_str


def classify_single(text, language, model, tokenizer, device, yes_ids, no_ids):
    """
    Classify a single document and return the law/crime score.

    Returns (score, generated_token_text) or raises on failure.
    """
    prompt_str = format_prompt(text, language, tokenizer)
    inputs = tokenizer(prompt_str, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    # Get logits for the last token position (next token prediction)
    logits = outputs.logits[0, -1, :]

    score = compute_score(logits, yes_ids, no_ids)

    # Get the argmax token for reference
    top_token_id = logits.argmax().item()
    token_text = tokenizer.decode(top_token_id)

    return score, token_text


def load_input_data(input_path):
    """Load input CSV. Expects columns: id, text, and optionally language."""
    rows = []
    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def load_existing_results(output_path):
    """Load already-processed document IDs from output file for resumption."""
    done_ids = set()
    if not os.path.exists(output_path):
        return done_ids
    with open(output_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            done_ids.add(row["id"])
    return done_ids


def save_results(results, output_path, mode="a"):
    """Append results to the output CSV."""
    if not results:
        return
    write_header = mode == "w" or not os.path.exists(output_path)
    fieldnames = ["id", "score", "token", "language", "error"]
    with open(output_path, mode, encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(
        description="Classify political texts as law/crime-related using "
        "Llama 3.1 via HuggingFace Transformers."
    )
    parser.add_argument(
        "--input", required=True, help="Path to input CSV with columns: id, text"
    )
    parser.add_argument(
        "--output", required=True, help="Path to output CSV for scores"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="If set, only process a random sample of N documents",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language of the texts (danish/spanish/dutch/english). "
        "If not set, reads from 'language' column in input CSV.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_ID,
        help=f"Model ID to load (default: {MODEL_ID})",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization (use fp16 instead)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming from existing output",
    )
    args = parser.parse_args()

    # Resolve language
    if args.language:
        lang_key = args.language.lower()
        if lang_key not in LANGUAGE_MAP:
            print(f"Error: unknown language '{args.language}'. "
                  f"Choose from: {list(LANGUAGE_MAP.keys())}")
            sys.exit(1)
        default_language = LANGUAGE_MAP[lang_key]
    else:
        default_language = None

    # Load input data
    print(f"Loading input data from {args.input}...")
    rows = load_input_data(args.input)
    print(f"  Loaded {len(rows)} documents.")

    # Sample if requested
    if args.sample is not None and args.sample < len(rows):
        import random
        random.seed(42)
        rows = random.sample(rows, args.sample)
        print(f"  Sampled {len(rows)} documents.")

    # Check for resume
    if not args.no_resume:
        done_ids = load_existing_results(args.output)
        if done_ids:
            rows = [r for r in rows if r["id"] not in done_ids]
            print(f"  Resuming: {len(done_ids)} already done, {len(rows)} remaining.")
    else:
        # Start fresh — write header
        if os.path.exists(args.output):
            os.remove(args.output)

    if not rows:
        print("No documents to process. Done.")
        return

    # Load model
    model, tokenizer, device = load_model(args.model, use_4bit=not args.no_4bit)

    # Find Yes/No token IDs
    yes_ids, no_ids = get_yes_no_token_ids(tokenizer)
    print(f"  Yes token IDs: {yes_ids}")
    print(f"  No token IDs: {no_ids}")

    # Process documents
    results_buffer = []
    n_errors = 0
    t_start = time.time()

    for i, row in enumerate(tqdm(rows, desc="Classifying")):
        doc_id = row["id"]
        text = row["text"]

        # Determine language
        if default_language:
            language = default_language
        elif "language" in row:
            lang_key = row["language"].lower()
            language = LANGUAGE_MAP.get(lang_key, row["language"])
        else:
            print(f"Error: no language specified for document {doc_id} "
                  "and no --language flag set.")
            sys.exit(1)

        # Truncate very long texts to avoid context overflow
        max_chars = 4000
        if len(text) > max_chars:
            text = text[:max_chars]

        try:
            score, token_text = classify_single(
                text, language, model, tokenizer, device, yes_ids, no_ids
            )
            results_buffer.append({
                "id": doc_id,
                "score": f"{score:.6f}",
                "token": token_text.strip(),
                "language": language,
                "error": "",
            })
        except Exception as e:
            n_errors += 1
            results_buffer.append({
                "id": doc_id,
                "score": "",
                "token": "",
                "language": language,
                "error": str(e),
            })

        # Periodic save
        if len(results_buffer) >= SAVE_INTERVAL:
            save_results(results_buffer, args.output)
            results_buffer = []
            elapsed = time.time() - t_start
            docs_done = i + 1
            rate = docs_done / elapsed
            remaining = (len(rows) - docs_done) / rate if rate > 0 else 0
            tqdm.write(
                f"  Saved checkpoint at {docs_done}/{len(rows)} docs "
                f"({rate:.1f} docs/sec, ~{remaining/3600:.1f}h remaining)"
            )

    # Final save
    save_results(results_buffer, args.output)

    elapsed = time.time() - t_start
    print(f"\nDone. Processed {len(rows)} documents in {elapsed:.0f}s "
          f"({len(rows)/elapsed:.1f} docs/sec).")
    print(f"  Errors: {n_errors}")
    print(f"  Output: {args.output}")


if __name__ == "__main__":
    main()
