# 🧠 Deep Agents Course Project

A hands-on implementation of **Deep Agents** — a LangGraph-based agent architecture (the pattern behind Claude Code, Deep Research, and Manus) — culminating in a full-featured **Streamlit chatbot** that demonstrates every core concept end-to-end.

> Built while working through the `deepagents` library: from a single basic agent notebook up to a production-style app with swappable memory backends, subagents, and skills.

---

## What this project shows

Most "AI agent" demos are a single LLM call wrapped in a tool loop. This project instead implements the **Deep Agent architecture** — four pillars that let an agent handle long-horizon, multi-step work reliably:

| Pillar | What it solves | Where it lives |
|---|---|---|
| **Planning** (`write_todos`) | Keeps a multi-step task on track by maintaining an explicit, updatable todo list instead of relying on the model to "remember" the plan | `app.py`, notebook 1 |
| **Virtual File System** (`ls`, `read_file`, `write_file`, `edit_file`) | Context offloading — bulky tool output (search results, drafts, research notes) is written to files instead of bloating the conversation window | `app.py`, notebook 1 & 3 |
| **Subagents** (`task` tool) | Delegates self-contained work to child agents with their own isolated context window, own tools, and optional structured output — preventing context pollution in the parent | `app.py`, notebook 4 |
| **Engineered System Prompt** | A detailed base prompt (Claude-Code-style) teaches the agent *when* and *how* to plan, offload, and delegate | `app.py`, `AGENTS.md` |

On top of these four pillars, the project layers additional production concerns:

- **Context engineering** — a durable `AGENTS.md` file is loaded into the agent's context (via `memory=`) so it always "knows" its own architecture and conventions, without re-deriving it every turn.
- **Agent Skills** — modular `SKILL.md` playbooks (AWS, LangGraph, Python, Report-Writer) that the agent discovers and reads on demand rather than keeping in its default prompt.
- **Swappable backends** — the exact same agent logic runs against three different storage strategies:
  - `StateBackend` — ephemeral, in-memory, scoped to a single thread
  - `FilesystemBackend` — real files on disk (sandboxed via `virtual_mode`)
  - `StoreBackend` — durable, cross-thread memory via a LangGraph `Store`
- **Structured output subagents** — a subagent constrained to a Pydantic schema (`ResearchFindings`: summary, confidence, sources) so downstream code gets typed, validated data instead of free text.
- **Conversation memory** — a LangGraph `checkpointer` gives each chat thread persistent, resumable state across turns.
- **Multi-provider model support** — the model is swappable at runtime between OpenAI (`gpt-5.x`, `gpt-4.1`) and Groq (`qwen3-32b`) via `init_chat_model`-style provider:model strings.
- **Custom tools** — live web search via the Tavily API, wired in as a first-class agent tool.

## Why this matters (interview-relevant concepts)

- **Agentic system design**, not just prompt engineering — planning loops, isolated subagent context windows, and context-window management (offloading to files) are the same techniques production coding agents use.
- **LangGraph fundamentals** — graphs, checkpointers, stores, and state schemas.
- **Memory architecture tradeoffs** — understanding when to use ephemeral per-thread state vs. durable cross-thread memory, and the tradeoffs of each (implemented, not just discussed).
- **Structured output / schema-constrained generation** with Pydantic for reliable, typed LLM output.
- **Tool use & function calling**, including sandboxing a filesystem tool to a safe root directory.
- **Provider-agnostic model integration** — swapping between OpenAI and Groq without changing agent logic.

## Project structure

```
app.py                          # Streamlit chatbot — wires up every feature below
main.py                         # Minimal entrypoint
DeepAgentsDemo/
  1-BasicsDeepAgents.ipynb      # create_deep_agent, custom model/prompt/tools, planning, virtual FS
  2-contextengineering.ipynb    # AGENTS.md, memory=, checkpointer + thread_id, Skills
  3-backends.ipynb              # StateBackend / FilesystemBackend / StoreBackend
  4-subagents.ipynb             # Custom subagents + structured-output subagent
  projects/AGENTS.md            # Durable context file describing the agent's own architecture
  skills/                       # aws/ LangGraph/ Python/ Report-Writer/ — SKILL.md playbooks
```

## Running it

```bash
uv sync                 # or: pip install -r requirements.txt
streamlit run app.py
```

Requires a `.env` with the relevant API keys (`OPENAI_API_KEY` and/or `GROQ_API_KEY`, plus `TAVILY_API_KEY` for web search).

## Tech stack

`deepagents` · `langgraph` · `langchain` (OpenAI + Groq) · `streamlit` · `pydantic` · `tavily-python`
