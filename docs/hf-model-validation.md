# Hugging Face model validation

## Production embedding model

CONNOR uses [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), pinned to Hub commit `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. The model is public, MIT-licensed and produces 384-dimensional embeddings. It preserves the existing PostgreSQL `vector(384)` schema.

The previous default, [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), remains in the validation test as the baseline, pinned to `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

## Measured in-project comparison

Run: [HF Model Validation, GitHub Actions](https://github.com/samxkevin/Connor/actions/runs/51578470845)

The workflow downloaded the real public model weights anonymously on a GitHub-hosted CPU runner. It generated normalized 384-dimensional embeddings, indexed the six synthetic policy documents into a disposable PostgreSQL/pgvector database and evaluated six representative questions through CONNOR's retrieval implementation. The existing evidence threshold remained `0.42`; no threshold was lowered.

| Expected policy source | MiniLM baseline | BGE-small |
|---|---:|---:|
| Annual leave | 0.6454, rank 1 | 0.7975, rank 1 |
| Sick leave | 0.6624, rank 1 | 0.8211, rank 1 |
| Work from home | 0.7043, rank 1 | 0.7846, rank 1 |
| IT equipment, lost/damaged laptop query | 0.2588, not returned | 0.6007, rank 1 |
| Password and access | 0.5599, rank 1 | 0.7592, rank 1 |
| Helpdesk escalation | 0.6580, rank 1 | 0.8032, rank 1 |

**Result:** BGE-small retrieved all six expected sources at rank 1 (6/6). MiniLM retrieved five of six (5/6). For the equipment query, MiniLM ranked password and helpdesk passages above the relevant equipment passage; its relevant score was below the 0.42 cutoff. BGE returned the equipment passage at 0.6007.

This is a small, project-specific retrieval check over six synthetic policies and six questions, not a general benchmark or a claim of production accuracy.

## Re-indexing and safety

The database records the embedding model ID together with its pinned revision. When the configured model or revision changes, the existing source rows no longer match that identity and `index_policies()` replaces their vectors. This prevents vectors from different embedding spaces from being mixed. The benchmark itself writes only to a throwaway database, fingerprints the configured database before and after, and drops the throwaway database in cleanup.

The dedicated workflow runs weekly, on relevant pull requests, and manually. It uses public Hub models without an `HF_TOKEN`, and it does not create Hugging Face Jobs, paid Spaces or GPU workloads.


## Hosted Render Free demo

The Render Free deployment remains explicitly configured for FastEmbed with
`sentence-transformers/all-MiniLM-L6-v2` in `render.yaml`. This preserves
the already verified 512 MB text-first service. The BGE-small default and
pinned revision apply to the local/notebook configuration and the dedicated
model-validation workflow. Moving the hosted service to BGE requires a
separate FastEmbed build and retrieval verification; this change does not
alter the running Render service or its deployment branch.

## What this does not validate

This workflow validates the RAG embedding and retrieval path. It does not yet validate Qwen local text generation, faster-whisper transcription, Kokoro synthesis, physical microphone behavior, or a human-recorded voice session. Those require separate model-specific and human acceptance checks.
