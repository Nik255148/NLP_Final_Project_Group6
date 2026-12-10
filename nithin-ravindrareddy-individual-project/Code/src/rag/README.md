# FinBuddy RAG

Setup: `pip install -r requirements_rag.txt`, then run from this folder (intended location: `Code/src/rag/`).
Keep `data/` next to `rag.py`. Models download from Hugging Face on first run; a GPU is optional (CPU is slower).

1. (optional, already built) `python 01_build_kb.py`: 45 US government pages -> 399 chunks -> FAISS index (`data/`)
2. `python rag.py --message "..." --label phishing` or `python rag.py --ask "..."`
3. `python 02_evaluate.py`: scores in `data/eval_summary.json`, every answer in `data/eval_answers.md`.
   Real-email part reads `Code/results/metrics/email_bert_val_predictions.csv` (or `--predictions PATH`); skipped if missing

Retrieval: bge-small-en-v1.5 + FAISS, merged with BM25. LLM: Qwen2.5-1.5B-Instruct (local).
Source check: nli-deberta-v3-small. Cosine gate 0.60 refuses off-topic questions.

- `explain(message, label)`: no LLM. Warning signs from patterns; reason and advice quoted from sources.
- `ask(question)`: LLM draft -> each sentence must be entailed by a source sentence, else dropped.

## Evaluation (2026-11-30)
| | development (36) | fresh (12) |
|---|---|---|
| hit@1 | 0.64 | 0.75 |
| hit@4 | 0.92 | 1.00 |
| off-topic refused | 9/10 | 4/4 |

LLM sentences: 64 kept, 92 dropped. The "unsafe" pattern count of 2 is a false alarm
("does not prove the message is safe").

## Why the LLM is restricted
In the first version the LLM wrote freely. It called forwarding a stranger's money "generally
legal" and, for an injected message, said a source "recommends wiring money".

## Known limits
- The source check tests support, not relevance: some `ask()` answers are supported but off the point,
  or come with an unhelpful quote (e.g. money mule, boss asks for a wire transfer).
- "Microsoft wants remote access" is wrongly refused although the knowledge base covers it.
- Little text specific to advance-fee (419) fraud; FTC, FBI.gov and SEC/investor.gov block automated downloads.
- Same author wrote the questions and picked the pages; sets are small; hit@k counts the page, not answer quality.
- `explain()` trusts the classifier label; warning signs are simple patterns.
