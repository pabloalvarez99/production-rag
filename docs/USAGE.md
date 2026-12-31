# Using production-rag

Every command here runs on deterministic local providers unless it says otherwise. You need Docker with Compose; the scorecard step also needs Python 3.12 or later.

### 1. The demo stack and the UI, one command

```powershell
.\scripts\demo_setup.ps1          # macOS or Linux: ./scripts/demo_setup.sh
```

It starts Qdrant, rebuilds the `prag_demo` collection from `data/corpus` with the
deterministic embedder, and serves the UI at <http://localhost:8000/>. Ask both questions,
in this order:

1. *Why does hybrid search use reciprocal rank fusion?* — a grounded answer with clickable
   citation markers, the source passages behind them, and per-node timings.
2. *Who won the Antarctic underwater chess championship?* — an explicit refusal with its
   reason, which reads as a product decision only after the first answer proved the system
   will answer when it has evidence.

![The free-path UI answering with citations, then refusing a question the corpus cannot support](assets/production-rag-demo.gif)

*Both outcomes, recorded from the running stack by `python scripts/record_demo.py`: fake
embedder, fake LLM, local corpus. A plumbing demonstration, not a quality evaluation.
Details and the stills below: [docs/demo.md](demo.md).*

![Grounded answer with citations and pipeline timings](assets/ui-grounded.png)

![Deliberate refusal with its reason](assets/ui-refusal.png)

![Stream toggle on — same grounded contract after provisional deltas](assets/ui-stream.png)

![Service dependency failure rendered in the UI](assets/ui-service-failure.png)

Those captures are rendered pages of the running stack, not hand-taken. The capture scripts send
the query with their own request and do not click the button:
`pip install -e ".[docs]"`, `playwright install chromium`, then `python scripts/capture_ui.py`.
Every still keeps the **Stream the draft** toggle visible; `ui-stream.png` is the grounded
question with the toggle checked. The script fixes the viewport, questions, collection,
providers, request-id label and timing labels, so identical app and browser inputs produce
byte-identical PNGs, and it prints each SHA-256 digest for a second-run comparison. A change
to the templates or the stylesheet refreshes these files in the same pull request, so a
stale capture is provable rather than arguable.

### 2. Ingest and query without the UI

```bash
docker compose up -d --build
docker compose run --rm api python -m production_rag.ingest --source data/raw --embedder fake --recreate-collection
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/v1/query -H 'content-type: application/json' \
  -d '{"question":"Why does hybrid search use reciprocal rank fusion?"}'
```

`POST /v1/query` defaults to the local providers, so the request above needs no credential.
The same pipeline is reachable from the CLI, with the safe timing breakdown:

```bash
docker compose run --rm api python -m production_rag.query \
  --question "Why does hybrid search use reciprocal rank fusion?" --embedder fake --llm fake --debug
```

### 3. Both evaluation tiers

```bash
docker compose run --rm api python -m production_rag.evals.run --tier all --embedder fake --llm fake
```

The last line of stdout is a versioned JSON report carrying the aggregates, the per-case
results, and the provider identity of the run. `make reingest-fake`, `make eval-tier1`,
`make eval-tier2-fake` and `make eval-all-fake` wrap the same commands and add the writable
report mount; Windows users do not need `make`.

### 4. The scorecard artefact, end to end

Run this one on the host, with the stack up: it records the git commit, which the API image cannot do.

```bash
pip install -e .                  # in a virtual environment
python -m production_rag.evals.matrix --collection prag_matrix --ingest
python tools/render_docs.py            # rewrite the Scorecard region from the artefact
python tools/render_docs.py --check    # what CI runs: fail when the region is stale
```

It sweeps four configurations over the 60-item adversarial golden set and writes
`data/eval/reports/scorecard.json`, the only source the published table is allowed to have.
These runs validate data flow, contracts and plumbing. They are not a quality measurement.

## Optional paid providers

Nothing above needs a credential. Hosted providers are opt-in one flag at a time, a hosted
run refuses to start without `--yes-spend` after printing its cost estimate, and the provider
identity travels inside every report and every rendered number.

| Surface | Free default | Opt-in |
| --- | --- | --- |
| Dense embeddings | `--embedder fake`: deterministic hashes of the text | `--embedder openai` with `OPENAI_API_KEY` |
| Generation | `--llm fake`: extractive stitching of the retrieved passages | `--llm openai` |
| Rerank | `--rerank fake`: query-term overlap | `--rerank local` (one-time model download, no per-query spend) or `--rerank cohere` with `COHERE_API_KEY` |
| Tier-2 judge | `--judge fake`: lexical overlap | `--judge openai` with `RUN_LLM_EVALS=1` |

What the free path does and does not prove: the sparse branch is genuinely lexical, because
BM25 weights are computed from the text itself in pure Python, so fusion, reranking order,
citation resolution, refusal behaviour and the report contracts are all exercised for real.
The dense branch is not — a hash embedder makes a paraphrase match luck. That is why no
local-provider score is published as a quality result, and why the remaining work is one
hosted baseline rather than more features. [milestones](milestones.md) compares the free
and hosted path for each stage.

## What runs today

| Capability | State | Evidence or boundary |
| --- | --- | --- |
| Structural ingest with stable, citable chunk payloads | **LIVE** | `production_rag.ingest`; content-hashed chunk ids, bounded chunker |
| Dense + sparse retrieval fused with RRF | **LIVE** | `retrieval/hybrid.py`, `retrieval/rrf.py`; named sparse vectors in Qdrant |
| Cross-encoder reranking with fail-open degradation | **LIVE** | `retrieval/rerank.py`; local, optional Cohere, and deterministic adapters |
| Grounded generation with resolvable `[n]` citations | **LIVE** | `generation/citations.py` behind the LangGraph nodes in `graph/` |
| Refusal as a first-class response outcome | **LIVE** | `generation/guardrails.py`; insufficient evidence never invents support |
| Allowlisted metadata filters, failing closed | **LIVE** | `retrieval/filters.py`; a field outside `retrieval.filters.allowed_fields` is a typed 422, never a silently widened answer |
| Streamed answers that stay provisional until grounded | **LIVE** | `api/routes/query_stream.py`; `POST /v1/query/stream` sends deltas a client must not render as an answer, then one terminal event carrying the same body `POST /v1/query` returns — a refusal arrives there, never as an error |
| Server-rendered query UI | **LIVE** | `api/routes/ui.py` and htmx; pins the local embedder and generator, so the UI cannot bill |
| Metadata filter control on the UI | **LIVE** | `templates/index.html`; the field list is the deployment allowlist read from configuration, and a rejected filter renders the same typed 422 the API answers |
| Stream toggle on the UI | **LIVE** | `templates/index.html`; the draft is labelled unverified and is replaced by the grounded answer or by the refusal, so the guardrail is visible rather than described |
| Filter-aware in-process result cache | **LIVE** | `query_cache.py`; off by default, on in the local demo via `CACHE_ENABLED`; filters are part of the key (ADR-0013) |
| Health, readiness, request ids, structured logs | **LIVE** | `/health`, `/v1/ready`, middleware, caller-controlled safe diagnostics |
| Tracing seam | **LIVE** | Null tracer by default; Langfuse opt-in; optional OTel console via `PRAG_OTEL_CONSOLE` (off in CI) |
| Two-tier evaluation with paired statistics | **LIVE** | `evals/run.py`, `evals/matrix.py`, `evals/stats.py`; `--fail-under-hit` reports by default |
| Scorecard publication that fails closed | **LIVE** | `tools/render_docs.py` renders one artefact into this README; a stale region breaks CI |
| Human-readable free-path scorecard | **LIVE** | `docs/assets/scorecard.html` and local `GET /evals`; labels contract/plumbing, `billed=false`, `n`, not SOTA |
| Metrics export endpoint | **DECLARED** | Config shape exists; no `/metrics` route |
| Provider-backed quality numbers | **OUT** | The published table is a local-provider plumbing fixture |
| Auth, rate limits, production retry policy | **OUT** | Platform scope (P5), not represented as live here |

## The problem it solves

| Concern | Position taken here |
| --- | --- |
| Retrieval | Dense and sparse/BM25 retrieval run together in Qdrant and are fused with reciprocal rank fusion (RRF). |
| Precision | A cross-encoder reranker reorders fused candidates before generation. |
| Trust | The answer contract carries citations to the chunks used as evidence and can refuse when evidence is absent. |
| Change safety | Two offline evaluation tiers separate retrieval metrics from answer and citation metrics. |
| Operability | Environment-based configuration, structured logs, request correlation, health probes, and optional tracing seams. |

## How it was built

The repository was built milestone by milestone by an orchestrated engineering fleet. The
portfolio evidence is the ownership and integration discipline: commits and ADRs make each
decision and handoff reviewable.

| Seat | Ownership | Integration responsibility |
| --- | --- | --- |
| A1 — core | Package implementation and unit contracts | Land core modules first and leave a clean tree |
| A2 — surface | README, architecture/evaluation docs, ADR reconciliation, CI | Describe only code present at the integrated tip |
| A3 — glue | API/CLI/Make/PowerShell adapters and integration tests | Wire existing core modules without duplicating them |

The anti-collision protocol is explicit:

1. Each wave assigns files to one seat; another seat does not “help” across that boundary.
2. The merge order is **A1 → A2 → A3**, with a clean tree at every handoff.
3. Each seat verifies the integrated tip, not an uncommitted workspace shared with another seat.
4. Final verification runs from a clean clone so untracked modules cannot make local glue appear valid.

That last rule came from a real integration failure: a glue commit added Make targets for a
module that existed in a worker's directory but had not entered git. The local workspace
passed; the commit did not. The corrective rule is dependency-ordered landing plus
clean-clone verification. This is a build-control lesson, not a claim that autonomous
authorship replaces review.

Commit prefixes such as `feat(m4-a1)` and `feat(m5-a3)` preserve the wave and seat that owned
each change. ADRs preserve the non-obvious trade-offs separately from implementation commits.
