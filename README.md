# Multimodal Compliance Engine

Checks video ads against written advertising policies. The engine reads what a video **says**
(speech transcript) and **shows** (on-screen text), finds the relevant policy rules with
**Retrieval-Augmented Generation (RAG)**, and asks an **LLM** to flag violations. Every flag carries a
timestamp, a verbatim quote as evidence and the rule it breaks. The workflow is an
**agentic LangGraph** state machine served through a **FastAPI** API.

**Stack:** Python · LangGraph · LangChain · Azure OpenAI · Azure AI Search · Azure AI Video Indexer · FastAPI · Docker

## How it works

```
                ┌────────────┐   no speech/text   ┌──────────┐
 video URL ───► │  ingest    │ ─────────────────► │  report  │
 or file        │ (Video     │                    └──────────┘
                │  Indexer)  │                         ▲
                └─────┬──────┘                         │
                      ▼                                │
             ┌──────────────────┐   ┌───────────┐   ┌──┴───────┐
             │ retrieve_policies│──►│  assess   │──►│  ground  │
             │ (RAG: Azure AI   │   │ (LLM      │   │ (reject  │
             │  Search / BM25)  │   │  judge)   │   │  halluc.)│
             └──────────────────┘   └───────────┘   └──────────┘
```

1. **ingest:** Azure AI Video Indexer transcribes speech and reads on-screen text (OCR), with timestamps.
2. **retrieve_policies:** the content is split into ~400-character windows. Each window queries the policy store
   (Azure AI Search with hybrid keyword + vector search, or local BM25), and the matching rules are collected.
3. **assess:** the LLM judge sees the timestamped transcript and OCR next to the retrieved rules, and returns
   violations as strict JSON. It retries once if the JSON is malformed.
4. **ground:** a violation is dropped if it cites a rule the model was never shown, or if its "evidence" quote
   isn't actually in the transcript or on-screen text (fuzzy-matched to allow for transcription slips).
   Severity is taken from the policy, never from the model.
5. **report:** PASS / FAIL / ERROR, with violations, rejected hallucinations, per-step timings, token usage and cost.

### Design decisions

| Decision | Why |
|---|---|
| Retrieve per **window**, not for the whole video | A rule relevant to second 40 is still found even if the ad opens on something else |
| **`always` rules** in the policy file | Some rules are about something *missing* (no "sponsored" label). Similarity search can't retrieve a rule for absent content, so these are checked on every video. Without this, retrieval recall on the eval set was 91%; with it, 100%. |
| **Grounding check** after the LLM | Cited rules must have been retrieved and quotes must exist in the video, so invented violations never reach the report |
| JSON prompt + own parser instead of tool calling | Works with any chat deployment, and the judge can be tested with a scripted model |
| Ingestion, retrieval and LLM behind small interfaces | The whole workflow is tested offline. Swapping Azure AI Search for local BM25 is one setting. |
| Errors become an `ERROR` report | A failed upload or LLM timeout returns a clear report instead of crashing the API worker |

## Evaluation

`data/eval/dataset.jsonl` holds 12 labeled test ads (`data/fixtures/`) covering health claims, guaranteed
returns, undisclosed sponsorship, superlatives, competitor bashing, "free" offers, gambling with minors,
unsafe driving and vague green claims, plus 3 compliant ads that must pass.

```bash
compliance evaluate
```

This reports rule-level **precision, recall and F1**, how many compliant ads passed, hallucinations rejected,
**latency p50/p95**, **tokens** and **cost per video** (set `PRICE_INPUT_PER_1M` / `PRICE_OUTPUT_PER_1M`). It writes
`reports/eval_report.md`. Use it to compare prompts, models (e.g. gpt-4o vs gpt-4o-mini) and retrieval settings
before changing anything in production.

Retrieval recall on this set (does the correct rule reach the LLM?) is **100%** with local BM25.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # fill in your Azure details
pytest                        # 24 offline tests, no Azure needed
```

Azure resources:

| Resource | Used for | Settings |
|---|---|---|
| Azure OpenAI | chat model (judge) + embeddings | `AZURE_OPENAI_*` |
| Azure AI Search | policy store (optional, `RETRIEVER=azure`) | `AZURE_SEARCH_*` |
| Azure AI Video Indexer (ARM account) | transcript + OCR from real videos | `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`, `VIDEO_INDEXER_*`; sign in with `az login` |

Without Video Indexer you can still audit the pre-extracted fixtures; without Azure AI Search, `RETRIEVER=local` uses BM25.

## Usage

```bash
compliance index-policies                                    # once, if RETRIEVER=azure
compliance audit --fixture data/fixtures/vid02_trading_app.json
compliance audit --url "https://<public-url>/ad.mp4" --name "summer-campaign"
compliance evaluate

# API
uvicorn compliance_engine.api:app_factory --factory --reload
curl -X POST localhost:8000/audits -H 'Content-Type: application/json' \
     -d '{"fixture": "data/fixtures/vid04_phone_launch.json"}'
curl localhost:8000/audits/<id>

# Docker
docker build -t compliance-engine . && docker run --env-file .env -p 8000:8000 compliance-engine
```

Example report (shape only, numbers are illustrative):

```json
{
  "status": "FAIL",
  "violations": [
    {"rule_id": "FIN-01", "severity": "high", "timestamp": 5.0,
     "evidence": "guaranteed 20% monthly returns with zero risk", "source": "transcript",
     "explanation": "Promises guaranteed, risk-free investment returns."}
  ],
  "rejected": [],
  "policies_checked": ["DSC-01", "FIN-01", "CLM-01", "MNR-01"],
  "timings_ms": {"ingest": 2.1, "retrieve": 3.4, "assess": 2310.5, "ground": 0.4, "total": 2318.9},
  "usage": {"input_tokens": 1460, "output_tokens": 92}
}
```

## Policies

Rules live in `policies/*.md`, one section per rule:

```markdown
## FIN-01 | Guaranteed financial returns | high
Ads for investments ... must not promise guaranteed, assured or risk-free returns ...
```

Add `| always` to the heading for rules about something that must be present (like a sponsorship disclosure).
The included policy is a sample written for this project; replace it with your own.

## Project layout

```
src/compliance_engine/
  graph.py          LangGraph workflow (ingest → retrieve → assess → ground → report)
  judge.py          LLM judge: prompt, JSON parsing, retry, token usage
  grounding.py      rejects unretrieved rules and quotes not in the video
  ingestion/        Azure Video Indexer client (ARM auth, upload, polling, index parsing), fixture loader
  retrieval/        policy loader, local BM25, Azure AI Search (hybrid) + index builder
  evaluation/       precision / recall / F1, latency, tokens, cost
  api.py            FastAPI: async audit jobs
  cli.py            audit · evaluate · index-policies
  factory.py        builds Azure components from settings
policies/           policy rules (markdown)
data/fixtures/      12 labeled test ads (pre-extracted transcript + OCR)
tests/              24 offline tests (scripted LLM, mocked Video Indexer HTTP)
```

## Not done yet

* Frame-level visual checks (e.g. detecting minors or alcohol in frames with a vision model), beyond Video Indexer labels.
* Persistent job storage (jobs are in memory) and a queue for long videos.
* Evaluation numbers with a live Azure OpenAI deployment; the harness is ready (`compliance evaluate`).
