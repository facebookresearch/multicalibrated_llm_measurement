# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""
Clean re-run of the Claude Opus 4.6 CAP classifications via the Message Batches API.

Replaces the original Claude Code sub-agent runs (see README.md). Differences:
  - one document per request (no shared context, no position effects);
  - no system prompt, no tools, no files: the request is exactly the prompt template;
  - only id/text/language are read for prompts; gold labels never enter a request
    (asserted below), and every request is written to an audit JSONL before submission;
  - pinned model ID, thinking off (omitted), sampling parameters left at API defaults.

Prompt templates are imported unchanged from claude_opus_inference.py.

Workflow (run from the repository root):
    python cap_analysis/opus/inference/api_batch_inference.py prepare --campaign binary --pilot 500
    python cap_analysis/opus/inference/api_batch_inference.py submit  --campaign binary --tag pilot
    python cap_analysis/opus/inference/api_batch_inference.py status  --campaign binary --tag pilot
    python cap_analysis/opus/inference/api_batch_inference.py collect --campaign binary --tag pilot
Omit --pilot (and use --tag full) for the full 30,000-document run.

Credentials: ANTHROPIC_API_KEY, or a profile from `ant auth login`.
"""

import argparse
import json
import os
import re
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import format_prompt  # noqa: E402

MODEL = "claude-opus-4-6"
MAX_TOKENS = {"binary": 32, "pyn": 48}
SAMPLE_CSV = "cap_analysis/data/opus_30k_sample.csv"
OUT_ROOT = "cap_analysis/data/inference_output"
# Batch prices are 50% of standard ($5 / $25 per MTok for Opus 4.6).
PRICE_IN, PRICE_OUT = 2.5 / 1e6, 12.5 / 1e6


def run_dir(campaign, tag):
    return os.path.join(OUT_ROOT, f"opus-4-6-api-{campaign}" + ("" if tag == "full" else f"-{tag}"))


def load_docs(pilot, seed):
    df = pd.read_csv(SAMPLE_CSV, usecols=["id", "text", "language", "subpop"])
    if pilot:
        # Stratified by sub-population; subpop is used only for selection.
        k = pilot // df.subpop.nunique()
        df = df.groupby("subpop", group_keys=False).sample(n=k, random_state=seed)
    return df[["id", "text", "language"]]


def build_params(campaign, doc):
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS[campaign],
        "messages": [{"role": "user", "content": format_prompt(campaign, doc)}],
    }


def cmd_prepare(a):
    docs = load_docs(a.pilot, a.seed)
    d = run_dir(a.campaign, a.tag)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "requests.jsonl")
    n_chars = 0
    with open(path, "w", encoding="utf-8") as f:
        for doc in docs.to_dict("records"):
            assert set(doc) == {"id", "text", "language"}, "only id/text/language may reach a prompt"
            params = build_params(a.campaign, doc)
            n_chars += len(params["messages"][0]["content"])
            f.write(json.dumps({"custom_id": str(int(doc["id"])), "params": params}, ensure_ascii=False) + "\n")
    est_in = n_chars / 3.0  # conservative chars/token for multilingual text
    est = est_in * PRICE_IN + len(docs) * MAX_TOKENS[a.campaign] * PRICE_OUT
    print(f"Wrote {len(docs):,} requests to {path}")
    print(f"Estimated cost at batch prices: <= ${est:,.2f} (~{est_in / 1e6:.1f}M input tokens)")


def client():
    import anthropic
    return anthropic.Anthropic()


def cmd_submit(a):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    d = run_dir(a.campaign, a.tag)
    state_path = os.path.join(d, "batch.json")
    if os.path.exists(state_path):
        sys.exit(f"{state_path} exists: this run was already submitted. Use status/collect.")
    with open(os.path.join(d, "requests.jsonl"), encoding="utf-8") as f:
        reqs = [json.loads(line) for line in f]
    batch = client().messages.batches.create(
        requests=[Request(custom_id=r["custom_id"], params=MessageCreateParamsNonStreaming(**r["params"])) for r in reqs]
    )
    with open(state_path, "w") as f:
        json.dump({"batch_id": batch.id, "n": len(reqs), "model": MODEL,
                   "submitted": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)
    print(f"Submitted {len(reqs):,} requests: batch {batch.id}")


def batch_id(campaign, tag):
    with open(os.path.join(run_dir(campaign, tag), "batch.json")) as f:
        return json.load(f)["batch_id"]


def cmd_status(a):
    b = client().messages.batches.retrieve(batch_id(a.campaign, a.tag))
    print(b.processing_status, b.request_counts)


YES_NO = re.compile(r"\b(yes|no)\b", re.I)
P_YES = re.compile(r"P\(Yes\)\s*:\s*\[?\s*([01](?:\.\d+)?|\.\d+)", re.I)
P_NO = re.compile(r"P\(No\)\s*:\s*\[?\s*([01](?:\.\d+)?|\.\d+)", re.I)


def parse(campaign, text):
    if campaign == "binary":
        m = YES_NO.search(text)  # first Yes/No; raw text is kept for audit
        return {"answer": m.group(1).capitalize() if m else None}
    y, n = P_YES.search(text), P_NO.search(text)
    p_yes = float(y.group(1)) if y else None
    p_no = float(n.group(1)) if n else None
    return {"score": p_yes, "p_yes": p_yes, "p_no": p_no}


def cmd_collect(a):
    d = run_dir(a.campaign, a.tag)
    lang = pd.read_csv(SAMPLE_CSV, usecols=["id", "language"]).set_index("id")["language"]
    rows, tok_in, tok_out = [], 0, 0
    for r in client().messages.batches.results(batch_id(a.campaign, a.tag)):
        row = {"id": int(r.custom_id), "result_type": r.result.type}
        if r.result.type == "succeeded":
            m = r.result.message
            text = "".join(b.text for b in m.content if b.type == "text")
            row.update(raw=text, stop_reason=m.stop_reason, message_id=m.id, model=m.model,
                       input_tokens=m.usage.input_tokens, output_tokens=m.usage.output_tokens,
                       **parse(a.campaign, text))
            tok_in += m.usage.input_tokens
            tok_out += m.usage.output_tokens
        rows.append(row)
    raw = pd.DataFrame(rows)
    raw["language"] = raw["id"].map(lang)
    raw.to_csv(os.path.join(d, "raw_results.csv"), index=False)
    cols = ["id", "answer", "language"] if a.campaign == "binary" else ["id", "score", "p_yes", "p_no", "language"]
    key = "answer" if a.campaign == "binary" else "p_yes"
    ok = raw[raw.get(key).notna()] if key in raw else raw.iloc[0:0]
    ok[cols].to_csv(os.path.join(d, "merged.csv"), index=False)
    print(f"{len(raw):,} results: {raw.result_type.value_counts().to_dict()}")
    print(f"parsed: {len(ok):,}; unparsed or failed: {len(raw) - len(ok):,} (see raw_results.csv)")
    if "stop_reason" in raw:
        print("stop reasons:", raw.stop_reason.value_counts(dropna=False).to_dict())
    print(f"tokens in/out: {tok_in:,} / {tok_out:,}; batch cost ~${tok_in * PRICE_IN + tok_out * PRICE_OUT:,.2f}")


def cmd_retry(a):
    """Re-send requests that stopped at max_tokens (model explained before answering) with more room.

    Same prompt and model; only max_tokens is raised. Uses the synchronous Messages API.
    Refusals are not retried. Updates raw_results.csv and merged.csv in place.
    """
    d = run_dir(a.campaign, a.tag)
    raw = pd.read_csv(os.path.join(d, "raw_results.csv"))
    todo = set(raw.loc[raw.stop_reason == "max_tokens", "id"].astype(str))
    with open(os.path.join(d, "requests.jsonl"), encoding="utf-8") as f:
        reqs = [r for r in map(json.loads, f) if r["custom_id"] in todo]
    c = client()
    for r in reqs:
        params = dict(r["params"], max_tokens=a.retry_max_tokens)
        m = c.messages.create(**params)
        text = "".join(b.text for b in m.content if b.type == "text")
        upd = dict(raw=text, stop_reason=m.stop_reason, message_id=m.id, model=m.model,
                   input_tokens=m.usage.input_tokens, output_tokens=m.usage.output_tokens,
                   retried_max_tokens=a.retry_max_tokens, **parse(a.campaign, text))
        i = raw.index[raw.id == int(r["custom_id"])][0]
        for k, v in upd.items():
            raw.loc[i, k] = v
    raw.to_csv(os.path.join(d, "raw_results.csv"), index=False)
    cols = ["id", "answer", "language"] if a.campaign == "binary" else ["id", "score", "p_yes", "p_no", "language"]
    key = "answer" if a.campaign == "binary" else "p_yes"
    raw[raw[key].notna()][cols].to_csv(os.path.join(d, "merged.csv"), index=False)
    print(f"retried {len(reqs)}; now parsed {raw[key].notna().sum():,} / {len(raw):,}; "
          f"stop reasons: {raw.stop_reason.value_counts(dropna=False).to_dict()}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["prepare", "submit", "status", "collect", "retry"])
    p.add_argument("--campaign", required=True, choices=["binary", "pyn"])
    p.add_argument("--tag", default=None, help="run name, e.g. pilot or full (default: pilot if --pilot else full)")
    p.add_argument("--pilot", type=int, default=0, help="stratified pilot size (prepare only)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--retry-max-tokens", type=int, default=1024, help="max_tokens for retry")
    a = p.parse_args()
    a.tag = a.tag or ("pilot" if a.pilot else "full")
    globals()[f"cmd_{a.command}"](a)


if __name__ == "__main__":
    main()
