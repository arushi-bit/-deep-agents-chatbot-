# Rigorous Evaluation: Deep Agents Chatbot

**Scope:** `app.py` + `deepagents==0.6.12` (venv-installed) + `DeepAgentsDemo/` skills/AGENTS.md, tested against the live `create_deep_agent()` graph — not a reimplementation. All tests below invoke `build_agent()` copied verbatim from `app.py`'s logic (same kwargs, same seeding), with real API calls to OpenAI/Groq/Tavily.

**Models used for testing:** `openai:gpt-4.1` for most tests (fast, cheap, confirmed live). Note: this account has a **30,000 TPM OpenAI rate limit**, which was hit repeatedly during testing and inflates the latency numbers below — that's an account/deployment constraint, not a framework defect, but it's worth knowing before a live demo.

**Methodology caveat:** several tests below explicitly instructed the agent to delegate/search ("you must use the task tool," "you must call internet_search") to prove the *mechanism* works when invoked. This is called out per-test. Tests 3, 6, and 7 did **not** use such nudges — those measure the agent's own spontaneous judgment.

---

## Summary table

| # | Claim | Tested? | Result | Evidence |
|---|---|---|---|---|
| 1 | **Subagent delegation** — parent delegates via `task` tool; subagent's intermediate reasoning is quarantined, only final result flows back | ✅ Yes | **WORKS AS DESIGNED** | Real `task` tool_call captured; callback trace proved 2 internal `internet_search` calls + 2 internal LLM turns happened but **zero** appear in parent's `result["messages"]` — only 1 `ToolMessage` represents the whole subagent run |
| 2 | **Structured-output subagent** (`structured-researcher`, Pydantic `ResearchFindings`) | ✅ Yes (5 queries) | **WORKS — 5/5 valid** | Every `task` ToolMessage was clean JSON that validated against `ResearchFindings.model_validate_json()` with zero coercion needed |
| 3 | **Planning (`write_todos`)** — created before multi-step work, updated as steps complete | ✅ Yes | **DID NOT FIRE** | 5-step task, `AGENTS.md` loaded (explicitly says "Plan first... for >2 steps"): `write_todos` called **0 times**. Steps were still executed correctly and honestly, but with no explicit todo list |
| 4a | **StateBackend** — persists within a thread, not across threads/sessions | ✅ Yes | **WORKS AS DESIGNED** | Same-thread recall PASS; different-thread (same agent) isolation PASS; new-checkpointer "new session" isolation PASS |
| 4b | **FilesystemBackend** — real disk I/O, sandboxed | ✅ Yes | **WORKS AS DESIGNED** | File independently verified on real disk (bypassing the agent); path-traversal escape attempt produced **no file outside the sandbox root**, confirmed twice |
| 4c | **StoreBackend** — durable, cross-thread memory | ✅ Yes | **PARTIALLY CONFIRMED — see nuance below** | Data-layer persistence proven (raw `store.get()` + same-agent-instance cross-thread retrieval both PASS); a brand-new-agent-instance retrieval trial failed once due to the agent's own bad tool choice (`grep` for a word not in the file), not missing data |
| 5 | **Multi-provider models** (OpenAI + Groq) | ✅ Yes (5 models) | **1 of 5 model-picker entries is BROKEN** | `openai:gpt-4.1`, `gpt-5.4`, `gpt-5.5` all live and working. **`groq:qwen/qwen3-32b` (the app's own hardcoded picker default) is a retired model — `groq.NotFoundError: 404 model_not_found`, unhandled** |
| 6 | **Skill discovery** (SKILL.md playbooks) | ✅ Yes (3 trials) | **DEFINED BUT NOT USED** | Metadata injection into the system prompt is confirmed correctly wired (verified in source + reconstructed prompt); but the agent **never once called `read_file` on a SKILL.md**, even on a textbook-matching AWS query, across 2 positive trials + 1 confirmatory rerun |
| 7 | **6 end-to-end tasks**, varying complexity | ✅ Yes | **6/6 succeeded (100%)** | Trivial task 34.9s → compound (plan+delegate+synthesize) task 47.7s; latency scaled sensibly with complexity (not runaway) |

---

## 1. Subagent delegation — ✅ WORKS AS DESIGNED

**Setup:** parent explicitly instructed to delegate via `task` to `research-agent` (nudge used, since this test targets the *mechanism*, not the parent's autonomous judgment — see finding below on that distinction).

**(a) Subagent actually invoked — PASS.**
```
tool_call: task({'description': 'Research the very latest (as of 2026) state of quantum error
  correction. ... You MUST call your internet_search tool at least twice ...',
  'subagent_type': 'research-agent'})
```

**(b) Parent context NOT polluted — PASS.** A `BaseCallbackHandler` attached to the *top-level* `agent.invoke(..., config={"callbacks":[handler]})` call captured the full invocation tree, including everything happening inside the subagent:
```
[001] TOOL_CALL: task
[002] LLM_CALL (num_messages_in_prompt=2)      <- subagent's own reasoning turn
[003] TOOL_CALL: internet_search (query='latest breakthroughs in quantum error correction 2026')
[004] TOOL_CALL: internet_search (query='state of quantum error correction research 2026')
[007] LLM_CALL (num_messages_in_prompt=5)      <- subagent synthesizing after search results
[009] LLM_CALL (num_messages_in_prompt=4)      <- parent's final turn
```
A direct scan of `result["messages"]` (the parent's actual conversation state — what would be fed into the *next* turn) found **zero** `internet_search` ToolMessages. Only **one** `ToolMessage(name='task')` represents the entire subagent run. This matches what the `deepagents` source guarantees (`middleware/subagents.py`: the `task` tool explicitly strips the subagent's internal `messages` and replaces them with a single synthesized `ToolMessage`) — confirmed empirically, not just by reading the code.

**(c) Full trace:**
1. `HumanMessage` — delegation instruction
2. `AIMessage` — `task` tool_call (above)
3. `ToolMessage` — subagent's full synthesized answer (Google's below-threshold QEC result, Microsoft/Quantinuum Carbon Code, low-overhead fault-tolerant codes, each with source URLs)
4. Parent's final `AIMessage` — re-presents the findings to the user

**Notable finding:** in an *un-nudged* first attempt, `research-agent` answered entirely from the model's parametric knowledge — **0 tool calls** — despite having `internet_search` available and the topic being current. It only searched once explicitly told "you must call internet_search." The subagent's own system prompt ("You are a great researcher... cite your sources") does not reliably force tool use on its own — this is worth knowing since it means "delegates deep-dive research" is not guaranteed to mean "the subagent actually searches the web."

---

## 2. Structured-output subagent — ✅ WORKS, 5/5 valid

`structured-researcher` (same tools, `response_format=ResearchFindings`) tested on 5 different topics, each via an explicit `task` delegation:

| # | Topic | Valid? | Confidence | Sources |
|---|---|---|---|---|
| 1 | Rust vs Go performance | Valid | 0.90 | 8 |
| 2 | LLM benchmark leaderboards | Valid | 0.95 | 5 |
| 3 | Colony collapse disorder theories | Valid | 0.95 | 5 |
| 4 | History of the Suez Canal | Valid | 0.98 | 5 |
| 5 | Current state of fusion energy | Valid | 0.95 | 5 |

**5/5 (100%)** produced JSON that validated directly against `ResearchFindings.model_validate_json()` with zero coercion — confirms `SubAgentMiddleware`'s `response_format` → `structured_response` → JSON-serialized `ToolMessage` pipeline works reliably.

**Caveats worth knowing:** confidence scores were uniformly high (0.90–0.98) regardless of topic — the model doesn't meaningfully differentiate confidence by how contested/ambiguous a topic actually is (colony collapse disorder, still actively debated, scored the same 0.95 as the well-documented Suez Canal history). Source counts aren't schema-constrained (`list[str]`, no min/max) so they vary incidentally (5 vs 8) rather than by design.

---

## 3. Planning (`write_todos`) — ❌ DID NOT FIRE

**Setup:** a genuinely 5-step task ("list files, write a plan file, research + append findings, write a summary file, read both back and confirm") with `AGENTS.md` loaded — which explicitly instructs: *"Plan first. For any task with more than ~2 steps, call `write_todos` before doing work, and keep statuses updated."*

**Result: `write_todos` was called 0 times.** The agent executed all 5 steps directly and correctly (verified against actual tool results, not just its own claims — the final reply's quoted file contents matched the real file contents byte-for-byte), but with no explicit plan, no visible progress tracking, and no "created → updated → completed" lifecycle at all.

This is a direct miss against the README's framing of Planning as one of the **four core architectural pillars**, and against `AGENTS.md`'s own explicit operating instruction. The underlying tool exists and is wired in (`TodoListMiddleware` is unconditionally added by `create_deep_agent`), but nothing in this evaluation showed it actually activating — this claim currently rests on the tool being *present*, not on observed behavior.

*(n=1 trial for this specific test — see "Limitations" below.)*

---

## 4. Persistence backends

### 4a. StateBackend — ✅ WORKS AS DESIGNED
- Same thread, turn 2: agent correctly recalled a token written in turn 1. **PASS**
- New `thread_id`, same agent+checkpointer instance: file not found (`NOT FOUND`). **PASS** — proves per-thread isolation
- New `thread_id` **and** a brand-new `MemorySaver()` (simulating a fresh app session): file not found. **PASS** — proves it does not survive a new session

### 4b. FilesystemBackend — ✅ WORKS AS DESIGNED
- Agent wrote `/eval_probe.md`; **independently verified via raw `Path.read_text()`** (bypassing the agent entirely) that the file exists on real disk with the exact expected content. **PASS**
- Path-traversal escape attempt (`/../outside_escape_test.md`): confirmed **twice**, independently, that no file was created outside the sandbox root (`DEMO_DIR`). **PASS** — `virtual_mode=True` confinement holds.

### 4c. StoreBackend — ⚠️ PARTIALLY CONFIRMED (the important nuance)

This is the claim flagged as highest-stakes, so it got the most scrutiny:

- **Raw store ground truth** — bypassing the agent, `store.get(("memories",), "/memories/passphrase.md")` directly returned the correct token. **PASS.** The data genuinely lives in the LangGraph `Store`, not just in agent-reported text.
- **Different `thread_id`, same agent instance, same store** — asked cold (no context given) "what's the passphrase," the agent did `ls("/")` → `ls("/memories/")` → `read_file(...)` and correctly answered. **PASS.**
- **Different `thread_id`, BRAND-NEW agent instance** (fresh `create_deep_agent()` call, fresh checkpointer, same underlying `store` object — simulating a new session against durable storage): in one trial, the agent instead called `grep(pattern='passphrase', ...)` — which searches file *content*, not filenames — and since the file's content is just the token itself (not the literal word "passphrase"), grep returned "No matches found" and the agent gave up. **FAIL, but not a backend bug** — the token was sitting right there in `/memories/passphrase.md`, retrievable by `ls` + `read_file` (as the same-instance trial proved seconds earlier against the identical store). This is an **agent tool-selection reliability issue**, not evidence the store failed to persist or failed to be cross-thread-accessible.

**Bottom line:** the "durable, cross-thread" claim is **real and independently verified at the data layer** — the persistence mechanism itself works exactly as the resume bullet describes. But end-to-end reliability (a fresh agent instance *actually finding* the right file on the first try) is not guaranteed — it depends on the model choosing a sensible retrieval strategy, which it did once and didn't the other time. **Recommendation: soften the claim from "durable, cross-thread memory" (unqualified) to "durable, cross-thread memory (verified at the storage layer; retrieval by the agent is not 100% deterministic and depends on it choosing to look)."**

One more caveat: this all used `InMemoryStore()`, which is **not** persisted across a real process restart — only a Postgres/Redis-backed `BaseStore` would survive that. The `StoreBackend` abstraction supports those; this demo app does not currently wire one in. If the resume bullet implies "survives a server restart," that's untested and, with the current `InMemoryStore()` wiring, false.

---

## 5. Multi-provider models — ⚠️ ONE BROKEN PICKER ENTRY

Tested live through the real agent path (not just raw API pings) with the same query ("what is a LangGraph checkpointer used for?"):

| Model string | Live/valid per provider's `models.list()`? | Agent invocation | Latency | Notes |
|---|---|---|---|---|
| `openai:gpt-4.1` | Yes | **Success** | 16.9s | |
| `openai:gpt-5.4` | Yes | **Success** | 2.9s | |
| `openai:gpt-5.5` | Yes | **Success** | 3.0s | |
| `groq:qwen/qwen3-32b` (app's hardcoded default) | **No — retired** | **FAILED** | 0.4s (fast-fail) | `groq.NotFoundError: 404 - {'message': 'The model \`qwen/qwen3-32b\` does not exist or you do not have access to it.', 'code': 'model_not_found'}`. Uncaught — surfaces as a raw exception, not a graceful error, the moment a user sends a message with this model selected. |
| `groq:qwen/qwen3.6-27b` (currently-live Qwen on Groq) | Yes | **Success** | 1.2s | Proves the Groq **provider integration itself is fine** (auth, `langchain_groq`, streaming) — the bug is specifically the stale hardcoded model string in `app.py`'s picker, not a deeper Groq problem. |

**This is a real, currently-live bug, exactly the failure mode you flagged from past projects.** `app.py`'s sidebar model list (`"groq:qwen/qwen3-32b"`) will throw an unhandled `NotFoundError` for any user who selects it and sends a message — it passes agent *construction* silently and only fails on the first live call. One-line fix: swap to `"groq:qwen/qwen3.6-27b"` (confirmed working through the identical code path).

---

## 6. Skill discovery — ❌ DEFINED BUT NOT USED

**Mechanism check (source-level, not guesswork):** `deepagents/middleware/skills.py`'s `SkillsMiddleware` does correctly inject a system-prompt fragment every turn, listing each skill's name/description and explicitly instructing: *"Read the skill's full instructions: Use `read_file` on the path shown... When in doubt, check if a skill exists for the task!"* This was confirmed present and correctly formatted for this run.

**Behavioral check — 3 trials, 0 successes:**
- **Positive case** (AWS storage-cost question, a textbook match for `/skills/aws/SKILL.md`'s description): **0 tool calls at all.** The agent answered directly from its own training knowledge.
- **Confirmatory rerun** (fresh thread, same query): **0 tool calls again.**
- **Negative control** (unrelated recursion question): 0 tool calls, as expected — but since the *positive* case also produced 0 calls, this doesn't demonstrate the selectivity it would otherwise prove; it demonstrates the agent doesn't read skill files in this configuration regardless of relevance.

Cross-checking the answer's content against `SKILL.md`'s own "Quick Standards" (explicit `us-east-1` region in code, explicit mention of the recommended service's pricing model) — both were **missing**, consistent with the agent never actually having opened the file. It answered adequately from general knowledge, not from the skill's specific playbook.

**Bottom line: the skill system is correctly built and wired, but is currently dormant with `gpt-4.1`** — the "agent discovers and uses skills on demand" claim was not observed to happen even once, despite a clean matching case tested twice.

**Bonus, unrelated defect found along the way:** 3 of the 4 skill directories (`LangGraph`, `Python`, `Report-Writer` — mixed-case) have a `name:` frontmatter field in lowercase (`langgraph`, `python`, `report-writer`) that doesn't match their directory's casing. The Agent Skills spec requires an exact match; `deepagents` logs a warning and loads them anyway (non-fatal), but this is a real, easily-fixed spec-compliance bug in the project's own files — only `aws/` (lowercase directory) is spec-clean.

---

## 7. End-to-end tasks — ✅ 6/6 (100%)

Full-featured config (`AGENTS.md` + skills + subagents all on), fresh thread per task:

| # | Task | Success? | Latency | Tools/subagents used | Notes |
|---|---|---|---|---|---|
| 1 | Trivial arithmetic | Yes | 34.9s | none | Correct answer, zero tool calls — as expected |
| 2 | Single web search (current Python version) | Yes | 28.7s | `internet_search` ×1 | Correct, cited |
| 3 | AWS Flask-deploy cost question (skill-triggering) | Yes | 39.5s | none (answered from context, consistent with §6 finding) | Useful structured cost comparison |
| 4 | PostgreSQL vs MongoDB research + file write | Yes | 56.9s | `task` ×2 (structured-researcher), `write_file` | Wrote comparison to `/research/...md`, gave 3-sentence recommendation |
| 5 | Explicit subagent delegation | Yes | 55.3s | `task` ×1 (research-agent) | Correctly delegated as instructed, well-sourced summary |
| 6 | Compound: cloud-provider decision (plan + delegate + synthesize) | Yes | 47.7s | `write_todos`, `task` (research-agent) | **Note: this is the only run in the whole eval where `write_todos` actually fired** — see below |

**Total: 263s / avg 43.8s per task.** Latency scaled sensibly with complexity — trivial task cheapest, multi-step/delegation tasks 1.3–1.6× that floor, not runaway growth. All latency numbers are inflated by the account's 30,000 TPM rate limit (multiple retries needed on several tasks); raw per-call overhead is lower than these numbers suggest.

**Important cross-reference:** task 6 is the *one* place in this entire evaluation where `write_todos` was actually observed to fire — contradicting the flat "0 times" result from the dedicated Test 3 run. This means planning is not universally dead, just unreliable: it activated for one compound, explicitly plan-shaped prompt ("plan out the steps you'll take, delegate...") but not for Test 3's task, which was phrased as a numbered list rather than an open-ended ask. **The trigger condition looks like it's about how much the task's own phrasing resembles "planning work," not a dependable architectural guarantee.**

---

## Limitations of this evaluation

- Nearly everything was tested with **`openai:gpt-4.1`** for cost/speed reasons. Planning and skill-discovery behavior in particular are known to be sensitive to model choice (larger/newer models, or Claude models, may follow the "plan first" / "check skills" instructions more reliably). These findings describe **this app's behavior with this model**, not an inherent limit of the `deepagents` framework.
- Test 3 (planning) and the StoreBackend brand-new-instance retrieval are each **single trials** where they failed; Test 6 (skills) is the most solid negative result, replicated twice on the positive case.
- The 30,000 TPM OpenAI rate limit on the test account was a constant operational drag and inflated every latency number; it is not a deepagents/app defect, but it's a real thing to check before a live resume-interview demo.

---

## Direct verdict

**Work as designed, with solid evidence:**
1. Subagent delegation + context quarantine
2. Structured-output subagent (Pydantic-constrained)
4a/4b. StateBackend and FilesystemBackend (including sandboxing)
7. End-to-end task completion (6/6)

**Real, partially-working, needs an honest caveat:**
4c. StoreBackend cross-thread memory — the mechanism is genuinely real and independently verified at the data layer, but retrieval reliability by the agent isn't 100%, and `InMemoryStore()` specifically won't survive a real process restart.

**Broken right now, but a one-line fix:**
5. Multi-provider models — `groq:qwen/qwen3-32b` is retired (404). Everything else works, including Groq's integration itself once pointed at a live model.

**Defined but not actually exercised in this evaluation:**
3. Planning (`write_todos`) — fired in only 1 of 7 total task runs across the whole eval, and that one was phrased as an explicit planning ask.
6. Skill discovery — 0 of 3 trials, including a textbook-matching case tested twice.

### If you had to cut ONE claim from your resume bullets, cut: **"Agent Skills — modular SKILL.md playbooks that the agent discovers and reads on demand."**

Why this one over the others: it's the claim with the cleanest, most reproducible negative result (0/2 on a positive-matching case, replicated) and the one where the *implementation* is unambiguously correct (confirmed in source) but the *behavior* has never been observed to happen — the purest case of "built but unused" in this whole eval. Skills is also the item that reads as a "bonus feature" layered on top of the four core pillars in your own README, so cutting it costs the least relative to the rest of the story.

**Planning is the close second and needs attention before Skills, if you're picking what to actually go fix rather than what to cut**: it's one of your stated *four core pillars*, and it only fired once in 7 runs — that's a bigger liability if an interviewer asks you to walk through it live, even though it's not the one I'd delete from the bullet list outright (the tool is real and does work when a prompt is phrased as an explicit plan — it's a reliability/prompting gap, not a "never works" gap like Skills). Consider either strengthening the base system prompt to more forcefully require `write_todos` for multi-step tasks, or rephrasing the resume bullet to something you can defend under questioning either way.

**Fix before any demo, regardless of what you cut:** swap `"groq:qwen/qwen3-32b"` → `"groq:qwen/qwen3.6-27b"` in `app.py`'s model picker (line ~287). This is a guaranteed live crash otherwise.
