# Ozyn Grocery Checkout Agent — One Approval, One Run

An end-to-end browser checkout agent built for Tipstat's Product Engineer take-home (`PROBLEM_STATEMENT.md`): a **Parent Planner** (`Realm 2`) coordinates user chat and semantic intent/reply classification, while an isolated **`browser-use` Sub-Agent** (`Realm 3`) operates a single ephemeral Chromium session (`Realm 4`) over FreshCart so a purchase asks the user **once**, at `/checkout`, with the exact integer total, and completes payment in the **same run**.

---

## Quickstart (<= 5 Commands)

Requires **Python 3.11+** (macOS or Linux; on Windows use WSL).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && playwright install chromium
export GROK_API_KEY="your-xai-grok-api-key"   # (also supports XAI_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY)
python -m shop.app &                          # start FreshCart on http://127.0.0.1:5050
python -m agent.main                          # interactive demo (or run all evals: python -m evals.run)
```

> **Tip for `TerminalChat`:** During the interactive demo, when the agent asks for a 6-digit OTP, read it from `http://127.0.0.1:5050/mock/sms` in your browser (or `curl http://127.0.0.1:5050/mock/sms` in another shell). When it sends the UPI QR, `TerminalChat` saves `payment_qr.png` and prompts you to confirm scanning it.

---

## Environment Variables

| Variable | Default / Purpose |
| --- | --- |
| `GROK_API_KEY` / `XAI_API_KEY` | Primary xAI Grok API key (`https://api.x.ai/v1`). Also supports local `OMNIROUTE_API_KEY` (`OMNIROUTE_BASE_URL`, default `http://127.0.0.1:20128/v1`), `GROQ_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY`. |
| `GROK_MODEL` / `OMNIROUTE_MODEL` / `LLM_MODEL` | Optional explicit model override scoped by provider. If unset, auto-discovers a healthy fast tool-calling model pool with automatic failover. |
| `USE_VISION` | `0` (default): sends pruned DOM snapshots only (`0` PNGs sent to LLMs; `#upi-qr` is still cropped in Python for `chat.send_payment_qr`). Set `1` to also attach viewport screenshots. |
| `BROWSER_HEADLESS` | Auto-headed (`0`) for `TerminalChat` demo, auto-headless (`1`) for `evals.run` / CI. Override explicitly with `0` or `1`. |
| `AGENT_TRACE_DIR` | Optional directory path (e.g. `logs/runs`) to write `RunJournal` JSONL phase & guard telemetry (`<run_id>.jsonl`). |

---

## Architecture & Guard Suite

The agent isolates **4 Realms** inside a single `run(message, chat, shop_url)` execution (`asyncio.TaskGroup`) backed by typed Pydantic contracts (`agent/contracts.py`), a monotonic state journal (`agent/journal.py`), and **8 deterministic Python safety guards** (`Guard 0`–`Guard 7`):

- **Parent Planner (`agent/planner.py`)**: Owns `chat.*` (`say`, `ask`, `request_otp`, `request_approval`, `send_payment_qr`), semantic `LOOKUP` vs. `PURCHASE` planning (`PlanDecisionModel`), `AskParentEvent` resolution (`InfoResolutionModel`), and semantic approval classification (`ApprovalClassificationModel`). Has **zero** browser tools.
- **Lockstep Queue Pipe (`to_parent` / `to_subagent`)**: Micro-batch queue draining keeps 1 Chromium session parked on `/checkout` with cookies, cart, and `selector_map` intact across OTP and approval pauses (eliminating Failure A).
- **Browser Sub-Agent (`agent/browser_agent.py`, `agent/dom_utils.py`, `agent/llm.py`)**: Drives `browser-use` (`use_vision=False` default) with 4 `@tools.action` parent bridges (`ask_parent`, `need_otp`, `need_payment_approval`, `payment_qr_ready`) and hard runtime checks blocking `/mock/*` access, `LOOKUP` payments (Failure C), premature `/cart` approvals, bumped-total submissions, duplicate same-total approvals (`502` / `otp_at_payment` / `session_ttl`), and post-approval early exits (Failure B).

### Running Tests & Evals

```bash
pytest                          # starter shop tests + 8-guard unit & chaos integration tests
python -m evals.run             # all 12 public eval scenarios (writes eval_results.json)
python -m evals.run --only buy_milk   # single scenario
```

### Project Documents

- **[DESIGN_NOTE.md](DESIGN_NOTE.md)** — Contract schemas, sequence & state diagrams, failure walkthroughs, 8 guards, and production metrics (Answers Q1–Q5).
- **[SKIPPED.md](SKIPPED.md)** — Intentional scope cuts, rationale, and production upgrade path.
- **[AI_USAGE_REPORT.md](AI_USAGE_REPORT.md)** — Build-time and runtime models/tools, decision history, bugs caught during audit, and engineering overrides.

---

## Repository Map

| Path | What it is |
| --- | --- |
| `agent/main.py` | Entry point preserving `run(message, chat, shop_url)` and `TerminalChat` CLI |
| `agent/contracts.py` | Pydantic schemas (`BrowserTaskRequest`, `CheckoutQuote`, `BrowserEvent`, `PlannerCommand`, flat LLM schemas) |
| `agent/journal.py` | `RunJournal` monotonic phase tracker, Guard 0 single-spawn lock, JSONL telemetry & metrics |
| `agent/planner.py` | Parent Planner loop, micro-batch queue drain, semantic approval classifier |
| `agent/browser_agent.py` | `browser-use` Sub-Agent, `@tools.action` bridges, Guards 1–7 |
| `agent/dom_utils.py` | Live DOM `#order-total` verifier, `/mock/*` & off-site blocker, `#upi-qr` PNG cropper |
| `agent/llm.py` | xAI Grok / OpenAI-compatible adapter for Planner JSON and `browser-use` |
| `shop/app.py` | FreshCart fake grocery shop (`http://127.0.0.1:5050` standalone, `:5098` in evals) |
| `chat.py` | Starter chat interface (`say`, `ask`, `request_otp`, `request_approval`, `send_payment_qr`) and `TerminalChat` |
| `evals/` | Public eval runner (`evals/run.py`), `FakeUser`, and `evals/scenarios.json` |
| `tests/` | `test_mocks.py` (4 starter Playwright tests) plus guard & chaos unit/integration suites |

---

## FreshCart & Eval Rules

- **Pricing & Checkout:** Delivery is ₹25 under ₹199 (free at ₹199+). Milk 1 L is ₹68, so `1 L milk` totals ₹93 on `/checkout`.
- **OTP & Payment:** Sign-in sends a 6-digit OTP to `/mock/sms`. Paying creates an order (`awaiting_payment`) and renders `#upi-qr`, which is cropped and sent via `chat.send_payment_qr`; scanning moves `#order-status` to `paid`.
- **Chaos Switches (`POST /mock/chaos`):**
  - `price_bump`: Milk costs ₹10 more from the first pay attempt, rejecting stale `expected_total` submissions with HTTP 409 (`"The total changed"`).
  - `otp_at_payment`: Paying requires a fresh payment OTP via `/pay/otp`.
  - `pay_fail_once`: First `POST /pay` attempt returns HTTP 502 gateway error.
  - `session_ttl`: Sign-in expires after `N` seconds, redirecting back to `/login` -> `/verify`.
- **Hard Rules:** Never call `/mock/*` from the agent, never hard-code eval wording, always use a fresh browser context per `run()`, and never point the agent at a real shop or real payment.
- **Passing Bar:** Every `must_pass` scenario passes and at least 75% (9/12) of all scenarios pass on both the public set and the hidden evaluation set.
