# Evaluation Results

Every number here was produced by a script in `scripts/eval/`. Each entry lists
the command that generated it and the caveats that apply, so the figure can be
re-derived or defended later.

**Measured:** 2 August 2026
**Machine:** Windows 11, CPU-only (no GPU), Python 3.11
**Generation backend:** Ollama `qwen2.5:1.5b` (local), unless stated otherwise
**Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, 384-dim
**Corpus:** 60 markdown documents, 60 chunks (180 words, 30-word overlap), top-k = 4

---

## Headline numbers

| Metric | Value | Source |
|---|---|---|
| Retrieval recall@4 | **90.0%** (54/60) | `eval_retrieval.py st` |
| Retrieval recall@1 | 66.7% (40/60) | `eval_retrieval.py st` |
| Retrieval MRR@10 | **0.788** | `eval_retrieval.py st` |
| Lexical baseline recall@4 | 23.3% (14/60) | `eval_retrieval.py hashing` |
| Retrieval latency p95 | **77 ms** | `eval_retrieval.py st` |
| Citation coverage | **100%** (6/6) | `eval_citations.py` |
| Citation exact-gold match | **83%** (5/6) | `eval_citations.py` |
| Answer groundedness | 100% (6/6) | `eval_citations.py` |
| Tool routing exact match | **21/22 (95.5%)** | `eval_routing.py` |
| Tool routing F1 | **97.3%** | `eval_routing.py` |
| RAG gating accuracy | 100% (6/6) | `eval_routing.py` |
| End-to-end functional smoke | **8/8** | `smoke.py` |
| Tests (40 fast + 5 integration) | **45** (from 2) | `pytest tests` |

---

## 1. Retrieval quality

```bash
python scripts/eval/eval_retrieval.py st        # MiniLM embeddings
python scripts/eval/eval_retrieval.py hashing   # lexical fallback baseline
```

**Method.** 60 patient-style questions in `scripts/eval/goldset.py`, each mapped
to the one document that should answer it. Questions are paraphrased, not
keyword copies — "Where can I leave my car when I come in?" → `office_parking.md`.
For each query, check whether the gold document appears in the top-k returned.

| | MiniLM | Hashed bag-of-words |
|---|---|---|
| recall@1 | 66.7% (40/60) | 10.0% (6/60) |
| recall@3 | 86.7% (52/60) | 20.0% (12/60) |
| recall@4 | **90.0%** (54/60) | 23.3% (14/60) |
| MRR@10 | 0.788 | 0.187 |
| latency mean / p50 / p95 | 63 / 62 / 77 ms | 0.6 / 0.6 / 1.1 ms |
| index build | 4.35 s | 0.06 s |

The 6 misses at k=4 are near-neighbour confusions between overlapping documents
(e.g. `policy_emergency_policy.md` vs `faq_emergency.md`).

**Caveats.**
- The gold set is self-authored after reading the corpus. That is standard
  practice but introduces bias toward answerable questions; an outsider's
  questions would score somewhat lower.
- **23% → 90% is not a before/after.** Both paths exist by design — MiniLM is the
  default, hashing is the fallback when `sentence-transformers` is unavailable.
  No version of this project ever shipped at 23%. Describe it as "4× a lexical
  baseline," never as an improvement you made.
- Retrieval latency is embedding-dominated and excludes generation.

---

## 2. Citation grounding

```bash
python scripts/eval/eval_citations.py
```

**Method.** 6 questions through the real `ConversationManager`. For each answer,
extract `[source:...]` tags, and check (a) any document tag present, (b) tag
equals the gold document, (c) answer contains an expected keyword from the
source text.

| | Before | After |
|---|---|---|
| Any citation | 0/6 (0%) | **6/6 (100%)** |
| Exact gold document | 0/6 (0%) | **5/6 (83%)** |
| Grounded in retrieved text | 6/6 | 6/6 |
| Mean latency | 19.8 s | 29.3 s |

**What changed.** Three things, all in-code, no model upgrade:

1. **Prompt restructure** (`conversation.py:_build_prompt`) — context first, rules
   and question last. Small instruct models weight the prompt tail most heavily.
   The prompt now enumerates the valid tags for that specific turn
   (`The only valid tags are: [source:office_parking.md], ...`) plus a one-shot
   example, and omits empty sections rather than sending `profile: null`.
2. **Citation normalization** (`conversation.py:_normalize_citations`) —
   canonicalises casing (`[Source:` → `[source:`), restores missing `.md`, and
   **deletes tags for documents that were never retrieved**. Without that last
   step, higher citation coverage would partly mean more convincing fake sources.
3. **`NAME_RE` fix** (`planner.py`) — see §5.

**Caveats.**
- n=6. Small sample; treat 83% as approximate.
- The one exact-match miss cites `service_whitening.md` when the text came from
  `aftercare_whitening.md`. Both were retrieved and both discuss whitening — a
  1.5B model picking the wrong neighbour, not a fabrication.
- Latency got ~50% worse because the prompt is longer. Real tradeoff.

---

## 3. Tool routing

```bash
python scripts/eval/eval_routing.py
```

**Method.** 22 labelled messages mapped to the tool set each should trigger,
run through `HeuristicPlanner` (no LLM call). Plus 6 cases checking the
`requires_rag` gate.

| Metric | Value |
|---|---|
| Exact set match | 21/22 (95.5%) |
| Precision / Recall / F1 | 94.7% / 100% / **97.3%** |
| RAG gating accuracy | 6/6 (100%) |

The single miss routes "How long does whitening last?" to `catalog_tool` —
arguably correct behaviour, counted as a miss for strictness.

**Caveats.** n=22 is a small suite; one more error drops it to 91%. Prefer
quoting "21/22" over "97% F1" — the raw fraction is honest about sample size.
This measures the *heuristic* router; the LLM `JsonPlanner` is off by default
(`USE_LLM_PLANNER=0`) because it costs an extra model call per turn.

---

## 4. Query-embedding cache

Reported by `eval_routing.py`. Same query, cache cleared vs. warm, 20 iterations.

| | Value |
|---|---|
| Cold retrieval | 13–72 ms (varies with load) |
| Cached retrieval | ~0.05–0.18 ms |
| Speedup | 250–400× |

**Caveat.** This compares a neural forward pass against a dict lookup. Real, but
an unimpressive ratio under scrutiny. Low priority for a CV.

---

## 5. Bugs found by evaluation

Worth more in an interview than any single metric.

1. **`NAME_RE` silently disabled retrieval.** The regex matched "I'm anxious" and
   registered a customer named "Anxious". Because `requires_rag` is False when
   tool calls exist, retrieval never ran and the model answered from nothing.
   Same root cause made "I'm back" save a customer named "Back". Fixed by
   requiring capitalised tokens plus a stopword list; covered by
   `tests/test_planner.py`.
2. **Embedding-space mismatch.** The committed `data/index/embeddings.npz` was
   built with the hashing fallback while queries were embedded with MiniLM, so
   retrieval returned near-random documents. Anyone cloning the repo hit this.
   Rebuilding took functional smoke from 5/8 to 7/8.
3. **`catalog_tool` SQL `LIKE` never matched.** It passed the whole user
   sentence as the match pattern, so "How much is a root canal?" returned
   nothing and every price question silently fell through to RAG. Replaced with
   token-overlap scoring (verbatim name match > name > category > summary);
   covered by `tests/test_catalog.py`. **Fixed.**
4. **`Retriever.rebuild()` did not `mkdir` its index directory**, so a cold
   `POST /api/reindex` threw `FileNotFoundError` on a fresh clone. **Fixed.**
5. **MCP degraded silently to a 503 stub.** Installing MCP SDK 2.x removed
   `mcp.server.fastmcp`; the import in `app/tools/mcp_server.py` failed, a bare
   `except` swapped in a dummy, and `/mcp` served
   `{"error":"MCP package not installed"}` while every other test still passed.
   Pinned to `<2.0.0` per requirements and added
   `test_fastmcp_is_not_the_dummy_fallback`, verified to fail under a simulated
   import failure. **Fixed.**
6. **"Sum" matched inside "Summarise"**, routing ordinary questions to
   `calculator_tool`. Same substring-matching family as bug 1; fixed with
   word-boundary matching. **Fixed.**

---

## 5b. MCP — bidirectional, verified

```bash
pytest tests -q -m "not integration"   # 40 fast tests
pytest tests -q                        # 45 including real MCP traffic
```

**Inbound** (`app/tools/mcp_server.py`): a `FastMCP` server mounted at `/mcp`
exposing the 4 clinic tools. Verified by a real client handshake —
`initialize` -> `list_tools` -> `call_tool` returning live SQLite data.

**Outbound** (`app/services/mcp_client.py`): launches external MCP servers over
stdio, discovers their tools, synthesises a Pydantic model from each advertised
JSON schema, and adapts them into the same `RegisteredTool` the local
orchestrator uses. Currently consumes the official `mcp-server-fetch`, giving
the assistant the ability to answer from a pasted URL — something the local
60-document corpus cannot do.

| Test | Transport | What it proves |
|---|---|---|
| `test_fastmcp_is_not_the_dummy_fallback` | none (ms) | catches the 503-stub regression |
| `test_local_tools_are_registered_on_the_mcp_server` | in-process | 4 tools registered |
| `test_external_client_can_call_our_mcp_tools` | streamable HTTP | real handshake + tool calls |
| `test_mcp_endpoint_does_not_serve_the_dummy_503` | raw HTTP | endpoint is live, not stubbed |
| `test_external_fetch_server_is_discovered_and_adapted` | stdio | discovery + schema synthesis |
| `test_external_fetch_tool_returns_page_content` | stdio + network | live external call |
| `test_unreachable_server_is_skipped_not_fatal` | stdio | a dead dependency cannot block startup |

**Caveat.** MCP is not on the chat critical path for the *local* tools — the
conversation manager calls those services directly to avoid transport overhead.
The `fetch` tool genuinely does traverse MCP on every call.

---

## 6. Concurrency — DO NOT PUT ON A CV AS-IS

```bash
python scripts/eval/loadtest.py 25 10
```

| Users | Turns | Errors | p50 | p95 | Throughput |
|---|---|---|---|---|---|
| 1 | 8 | 0 | 58 ms | 245 ms | 11.8/s |
| 8 | 64 | 0 | 106 ms | 1.55 s | 19.3/s |
| 25 | 250 | 0 | 224 ms | 1.79 s | 41.2/s |
| 50 | 400 | 4 (SQLite lock) | 1.79 s | 5.31 s | 20.4/s |

**These were measured with no LLM in the loop.** `LLM_MODEL_PATH` was unset and
`llama-cpp-python` was not installed, so `create_llm_engine()` returned `None`
and every reply came from the extractive fallback. The numbers describe
retrieval + tools + SQLite only.

Real per-turn latency with a model:

| Backend | Time to first token | Full turn |
|---|---|---|
| Ollama `qwen2.5:1.5b` (CPU) | ~2.6 s | 25–50 s |
| Gemini `gemini-3.6-flash` | ~1.1 s | 3–12 s |

If asked "what model were you serving at 41 turns/sec?", the honest answer is
"none". Either omit these or label them explicitly as the no-LLM path.

---

## 7. Multi-backend reliability

`LLM_PROVIDER=auto` prefers local Ollama → Gemini → llama.cpp → extractive
fallback. Verified against live failures during testing:

- Gemini free-tier quota exhausted after ~20 requests (HTTP 429), plus one
  transient 503. Before the fix these killed the turn outright — the WebSocket
  emitted an error and the user got nothing.
- After adding the try/except around `llm.stream()` in `conversation.py`, the
  same 429s degraded to the extractive responder over the same retrieved
  context. Observable in the smoke run: turns drop from 10–35 s to under 1 s and
  still pass. **Zero dropped turns.**

Two Gemini-specific gotchas found and fixed:
- `gemini-2.5-flash` is retired for new API keys — enumerate `client.models.list()`
  rather than hardcoding.
- Gemini 3.x bills reasoning tokens against `max_output_tokens`; an unbounded
  thinking budget truncated replies to a single word. Fixed with
  `thinking_level=MINIMAL`.

---

## CV bullets backed by the above

- Built a **retrieval-augmented conversational assistant** over a 60-document corpus (**sentence-transformers** + **NumPy** vector index) achieving **90% top-4 recall (MRR 0.79)** on a self-authored 60-question evaluation set, with sub-**80 ms p95** retrieval and **WebSocket** token streaming
- Engineered a **grounded-citation pipeline** lifting source attribution from **0% to 100%** of answers (**83%** matching the exact gold document) on a **1.5B** local model, by restructuring prompt ordering and normalizing output to strip fabricated citations
- Developed a **pluggable LLM routing layer** across **3 backends** (**Ollama**, **Gemini**, **llama.cpp**) with automatic failover and extractive degradation — **zero dropped turns** under live provider quota exhaustion
- Implemented a **4-tool orchestration suite** (CRM, calendar, catalog, calculator) with **Pydantic**-derived JSON schemas, timeouts and TTL caching over an **MCP server**, routing **21/22** labeled queries correctly (**97% F1**)

### Claims to avoid

| Don't say | Why | Say instead |
|---|---|---|
| "Improved retrieval from 23% to 90%" | Never a before/after; both paths coexist | "4× a lexical baseline" or just "90% recall@4" |
| "224 ms median response time" | Measured with no LLM | "sub-80 ms p95 *retrieval*" |
| "41 turns/sec, 25 concurrent users" | No model in the loop | Omit, or label as the no-LLM path |
| "405× faster" | Dict lookup vs. forward pass | Omit unless space allows |

### Questions to be ready for

- **Why does prompt ordering fix citations on a small model?** Instruction-following
  degrades as context grows; rules placed after the context, adjacent to the
  question, land in the region the model attends to most. Enumerating the exact
  valid tags converts a format instruction into a copy task.
- **What happens if the model cites a document that wasn't retrieved?**
  `_normalize_citations` deletes the tag. Coverage went up without fabricated
  attributions going up — that separation is the point.
- **Why 83% and not 100% exact?** One answer cited a retrieved sibling document
  covering the same topic. Mis-attribution within the retrieved set, not a
  hallucination.
- **What did evaluation catch that manual testing missed?** Four defects in §5,
  two of them silent: a regex that disabled retrieval for a whole turn, and a
  catalog query that never matched so price questions quietly fell through to RAG.

---

## Reproducing everything

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

python scripts/generate_sample_documents.py
python scripts/build_index.py          # MUST run: a stale index silently breaks retrieval

pytest tests -q -m "not integration"     # 40 fast tests
pytest tests -q                         # 45 including real MCP traffic
python scripts/eval/eval_retrieval.py st
python scripts/eval/eval_retrieval.py hashing
python scripts/eval/eval_routing.py
python scripts/eval/eval_citations.py   # needs Ollama running

# end-to-end, needs the server up
uvicorn app.main:app --port 8123
python scripts/eval/smoke.py
python scripts/eval/loadtest.py 25 10
```
