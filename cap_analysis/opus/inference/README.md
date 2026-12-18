# Claude Opus 4.6 inference (CAP application)

The classifications used in the paper come from Anthropic's Message Batches API
(`api_batch_inference.py`), with the prompt templates in `prompts.py` (SI Section S1.9).

- Model `claude-opus-4-6`; one document per request; no system prompt, tools or file
  access; API-default sampling; texts truncated to 4,000 characters.
- Two independent campaigns on `cap_analysis/data/opus_30k_sample.csv`:
  `binary` (Yes/No) and `pyn` (directly elicited P(Yes), without first answering).
- Only the document id, text and language enter a request (asserted in code).

Outputs, released in `cap_analysis/data/inference_output/opus-4-6-api-{binary,pyn}/`:

| file | content |
|---|---|
| `requests.jsonl.gz` | every request exactly as submitted (gzip) |
| `raw_results.csv` | every raw model response |
| `merged.csv` | parsed answer / P(Yes) per document (used by the analyses) |
| `batch.json` | batch metadata |

Re-running (needs `ANTHROPIC_API_KEY`; about $50 per campaign at batch prices; results
differ slightly from the released ones because sampling is not seeded):

```bash
make inference-opus      # or, per campaign:
python cap_analysis/opus/inference/api_batch_inference.py prepare --campaign binary
python cap_analysis/opus/inference/api_batch_inference.py submit  --campaign binary --tag full
python cap_analysis/opus/inference/api_batch_inference.py status  --campaign binary --tag full
python cap_analysis/opus/inference/api_batch_inference.py collect --campaign binary --tag full
python cap_analysis/opus/inference/api_batch_inference.py retry   --campaign binary --tag full  # re-sends truncated responses
```
