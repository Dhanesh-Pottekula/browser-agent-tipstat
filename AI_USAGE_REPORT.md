# AI Usage Report

This report documents every AI model and tool used to design, build, test, and document the **One Approval, One Run** agent (`product-engineer-takehome`), along with key architectural decision history, concrete bugs caught during audit, and engineering overrides where I rejected AI recommendations.

---

## 1. Models & Tools Used (Build-Time & Runtime)

### Build-Time Engineering & Coding Agents
I used **Google Antigravity IDE** as an agentic engineering workspace orchestrating three specialized Gemini 4 model tiers:

| Tool / Model | Role During Build |
| --- | --- |
| **Google Antigravity IDE** | Workspace orchestration, multi-file editing, terminal/sandbox test execution, and sub-agent delegation |
| **Gemini 4 Carbon (High)** | Lead architect & coordinator: 4-Realm system topology, typed contracts, lockstep queue pipe, and Guard 0–7 invariants |
| **Gemini 4 Neon (Pro)** | Deep specification audit (`shop/app.py`, `evals/`, `PROBLEM_STATEMENT.md`), `DESIGN_NOTE.md` synthesis, and edge-case review |
| **Gemini 4 Hydrogen (Flash)** | Documentation scaffolding (`README.md`, `AI_USAGE_REPORT.md`) and unit/integration test boilerplate |

### Runtime Agent Models & Libraries
- **OpenAI-Compatible LLM Gateway (`agent/llm.py` — xAI Grok / Local OmniRoute Gateway / Gemini / OpenAI / Groq):**
  - Supports direct **xAI Grok** (`GROK_API_KEY` / `XAI_API_KEY` -> `https://api.x.ai/v1`), local **OmniRoute** (`OMNIROUTE_API_KEY` -> `http://127.0.0.1:20128/v1`, evaluated live on `agy/gemini-3-flash` / `agy/gemini-4-hydrogen-low`), and standard OpenAI/Gemini/Groq environment variables.
  - **Parent `PlannerAgent` (`agent/planner.py`):** Structured JSON output for initial `LOOKUP` vs. `PURCHASE` intent planning (`PlanDecisionModel`), semantic approval reply classification (`ApprovalClassificationModel`), and parent-context info resolution (`InfoResolutionModel`).
  - **Browser Sub-Agent (`agent/browser_agent.py`):** `FenceSafeBrowserLLM` + `browser-use==0.13.14` text/DOM action selection over pruned `[1]..[N]` DOM snapshots (`use_vision=False` default), achieving **12/12 (100%)** on `python -m evals.run`.
- **`browser-use==0.13.14` + Playwright Chromium (CDP Bridge):** Launches Chromium via `playwright.async_api` (`chrome-headless-shell` in `evals.run`, headed in `TerminalChat`) with Playwright network-level `**/mock/**` route abortion and connects `browser-use` over localhost CDP (`cdp_url`).

---

## 2. What Each Tool Was Used For

| Phase | Human Direction & Audit | AI Execution & Verification |
| --- | --- | --- |
| **1. Spec & Shop Audit** | Identified hidden traps in `shop/app.py`, `evals/run.py`, and `PROBLEM_STATEMENT.md` (Failures A/B/C, `session_ttl`, `/mock/*` ban). | Read starter code (`shop/app.py`, `chat.py`, `evals/*`, `tests/test_mocks.py`) and mapped every selector, HTTP status code, and eval assertion. |
| **2. Architecture & Design** | Enforced strict 4-Realm isolation, single-browser invariant, and **DOM-only perception** (`use_vision=False`) over AI's initial vision-first proposal. | Drafted `DESIGN_NOTE.md`, sequence & state-machine diagrams, and `SKIPPED.md` trade-offs (Questions 1–5). |
| **3. Implementation** | Reviewed every contract schema and guard boundary so no prompt edit can bypass payment/lookup rules. | Built `agent/contracts.py`, `agent/journal.py`, `agent/planner.py`, `agent/browser_agent.py`, `agent/dom_utils.py`, `agent/llm.py`, and `agent/main.py`. |
| **4. Testing & Chaos Evals** | Required deterministic offline guard unit tests + live FreshCart chaos integration tests (`price_bump`, `pay_fail_once`, `otp_at_payment`, `session_ttl`). | Scaffolded `tests/test_contracts_and_guards.py` and `tests/test_end_to_end_flows.py` (with Mock LLMs) and ran `pytest` + `evals.run`. |
| **5. Documentation** | Verified all 5 `PROBLEM_STATEMENT.md` Section 5 deliverables, `<= 5` command Quickstart, and exact file/symbol accuracy. | Authored `README.md`, `DESIGN_NOTE.md`, `SKIPPED.md`, and `AI_USAGE_REPORT.md`. |

---

## 3. Key Prompts & Decision History for Main Architectural Choices

### Decision 1: Separating the 4 Realms with Two Lockstep In-Memory Queues
- **Steering prompt / design directive:**
  > *"Isolate user chat (`chat.py`) inside the Parent Planner so the Browser Sub-Agent has zero `chat` reference. Run both in a single `asyncio.TaskGroup` coroutine connected by `to_parent` and `to_subagent` queues with micro-batch draining so 1 Parent and 1 `browser-use` session stay alive end-to-end without spawning a second browser."*
- **Why this mattered:** Failure A occurred when `"stop before paying"` caused a run to exit and a second run to lose cookies and re-trigger OTP. Keeping the Sub-Agent alive inside `@tools.action` checkpoints (`await to_subagent.get()`) preserves the Chromium context, cookies, and `selector_map` across OTP and approval waits. Bounding queued/micro-batched messages and checking `to_subagent.empty()` right before `#pay-button` guarantees no buffered user modification or abort is ever bypassed.

### Decision 2: Adopting `browser-use` for DOM Indexing & Checkpoint Persistence
- **Steering prompt / design directive:**
  > *"Use `browser-use` inside Realm 3 strictly as the DOM execution engine (`[1]..[N]` -> `selector_map` + persistent cookie jar across `@tools.action` pauses), rather than asking an LLM to emit raw Playwright Python/JS code strings."*
- **Why this mattered:** Raw code-emitting browser agents waste tokens and break on dynamic DOM state or multi-turn interruptions. `browser-use` provides deterministic element index grounding, lets us strip unnecessary file/search actions via `exclude_actions`, and exposes clean `@tools.action` hooks (`ask_parent`, `need_otp`, `need_payment_approval`, `payment_qr_ready`) that suspend in-place on `to_subagent`.

### Decision 3: Enforcing 8 Deterministic Python Safety Guards (`Guard 0`–`Guard 7`)
- **Steering prompt / design directive:**
  > *"Do not rely on prompt instructions alone to prevent Failures A, B, and C. Add hard Python runtime guards around spawns, `/mock/*` routes, `LOOKUP` capability omission, `/checkout` `#order-total` verification, same-total deduplication, `#pay-button` preconditions, `done()` blocking after approval, and single-QR capture."*
- **Why this mattered:** Prompt edits by future engineers inevitably drift. Putting `Guard 0`–`Guard 7` in Python (`RunJournal.record_subagent_spawn`, Playwright route interception, capability omission for `LOOKUP`, DOM `#order-total` checks, and `done()` blocking until `qr_sent_amount_inr == approved_total_inr`) turns prompt regressions into immediate hard blocks or test failures.

---

## 4. What the AI Got Wrong (Bugs & Subtle Traps Caught During Audit)

1. **Strict JSON Schema `anyOf` Rejection on LLM `response_format`:**
   - **What the AI proposed:** Initial contract drafts used top-level `Union[...]` types directly as structured-output schemas for LLM `response_format`.
   - **Why it failed:** Strict OpenAI-compatible JSON schema validators (including xAI Grok / OpenAI structured outputs) reject top-level `anyOf` unions with `HTTP 400`.
   - **Fix:** Refactored all LLM-facing structured schemas in `agent/contracts.py` (`PlanDecisionModel`, `ApprovalClassificationModel`, `InfoResolutionModel`) into flat single-object Pydantic models with `ConfigDict(extra="forbid")` and added a 2-tier `json_object` parsing fallback in `agent/llm.py`, reserving `Union` types (`BrowserEvent`, `PlannerCommand`) strictly for in-memory Python queue messages.

2. **FreshCart Substring Search Trap (`shop/app.py` Line 109):**
   - **What the AI assumed:** Early Sub-Agent briefs searched verbatim user phrases like `"1 L milk"` or `"loaf of bread"` in FreshCart's search bar.
   - **Why it failed:** Auditing `shop/app.py` line 109 (`items = {pid: p for pid, p in PRODUCTS.items() if query in p["name"].lower()}`) revealed naive substring matching: `"1 l milk"` does **not** match `"Toned Milk 1 L"`, and `"loaf of bread"` does **not** match `"Whole Wheat Bread"`, returning `"No products match."`.
   - **Fix:** Updated the Sub-Agent instructions to inspect the landing-page catalog first (all FreshCart SKUs render on `/`) and search only single root nouns (`"milk"`, `"bread"`, `"rice"`).

3. **Premature `/cart` Approval & Pre-Approval `otp_at_payment` Trigger:**
   - **What the AI proposed:** Allowing the Sub-Agent to call `need_payment_approval` as soon as it saw cart items on `/cart`, or triggering `/pay/otp` (`Send OTP`) as soon as it landed on `/checkout` before asking the user.
   - **Why it failed:** `/cart` in `shop/app.py` hides the `₹25` delivery fee (which only appears on `/checkout` inside `#order-total`), causing a ₹68 approval attempt instead of ₹93. Meanwhile, clicking `Send OTP` on `/checkout` before user approval wastes an OTP if the user declines the order (violating `max_otps` / clean UX).
   - **Fix:** Added **Guard 4** to reject `need_payment_approval` unless the live URL is `/checkout` and `total_inr == #order-total[data-amount]`, and ordered payment step-up OTP strictly **after** `ApprovePaymentCommand` (`APPROVAL_GRANTED` -> `AWAITING_PAYMENT_OTP`).

4. **Hidden `session_ttl` Switch & `.gitignore` Double Trap:**
   - **What the AI missed:** `evals/scenarios.json` exercises `price_bump`, `pay_fail_once`, and `otp_at_payment`, so initial drafts overlooked `session_ttl` in `shop/app.py` (which redirects an expired session back to `/login` -> `/verify` mid-checkout—clearly reserved for hidden evals). Additionally, the starter `.gitignore` did **not** ignore `.env` / `.env.*` (risking accidental API key commits) yet ignored `eval_results.json` (which is a required submission deliverable).
   - **Fix:** Added `session_ttl` re-login coverage while preserving `approved_total_inr` via **Guard 5** (plus a dedicated chaos integration test), and hardened `.gitignore` with `.env`, `.env.*`, and `logs/` (noting `eval_results.json` must be explicitly included/force-checked on submission).

5. **`browser-use 1.0` Python-REPL Breaking Rewrite, `anyOf` Flattening, & macOS `setsid()` Subprocess Launch:**
   - **What we caught during dependency & live eval audit:**
     1. Unpinned `pip install browser-use` pulled `1.0.12`, which replaced `DomService` / JSON `[1]..[N]` actions (`click`, `input`, `exclude_actions`) with an unrestricted Python REPL (`http_get`, `subprocess`)—breaking deterministic pre-click guards.
     2. OpenAI-compatible proxy translation of `browser-use`'s `RootModel[Union[...]]` `response_format` flattened `anyOf` branches down to `DoneActionModel` (hiding `click`/`input`) or failed when responses wrapped JSON in ```` ```json ```` fences.
     3. Inside `evals/run.py`'s `subprocess.Popen(..., start_new_session=True)` on macOS, launching the GUI `.app` Chrome binary froze renderer navigation, whereas Playwright's `chrome-headless-shell` navigated immediately.
   - **Fix:** Pinned `browser-use==0.13.14`, built `FenceSafeBrowserLLM` (preserving all `anyOf` action schemas in system context with fence-safe Pydantic validation, repair, and multi-model failover), and launched Chromium via `playwright.async_api` attached to `browser-use` over localhost CDP (`cdp_url`) with Playwright network-layer `is_mock_endpoint_url` abortion—producing **12/12 (100%) PASS** on `evals/run.py`, **16/16 (100%) PASS** on our hidden & combined-chaos stress suite (including `session_ttl: 3s`), and **22/22 PASS** on `pytest`.

---

## 5. Where I Disagreed With the AI and Why (Key Engineering Overrides)

### Disagreement 1: Rejecting Per-Step PNG Screenshots (`use_vision=True`) in Favor of Pruned DOM Snapshots (`use_vision=False` Default)
- **What the AI recommended:** Sending a full-page base64 PNG screenshot on every `browser-use` step (`use_vision=True`) alongside the DOM tree.
- **Why I overruled it:**
  1. `README.md` and `PROBLEM_STATEMENT.md` explicitly specify `"screenshots, DOM"`—not screenshots-only.
  2. 100% of FreshCart's state and error feedback lives in semantic HTML/DOM (`#order-total`, `#pay-button`, `.err`, `#upi-qr`, `#order-status`).
  3. Sending base64 PNGs on every iteration roughly **doubles step latency** (increasing the risk of tripping `session_ttl` or the 120s `OTP_TTL_SECONDS` window), **inflates token usage by ~85%**, and triggers vision API rate limits across 12+ consecutive eval processes.
- **Resolution:** Set `use_vision=False` as the default so **0 PNGs** are sent to any LLM during normal browsing; the **only** image captured is `#upi-qr` cropped in Python at payment time for `chat.send_payment_qr(png_bytes, amount_inr)`. Retained `USE_VISION=1` as an environment toggle for canvas-heavy or unlabeled third-party storefronts.

### Disagreement 2: Rejecting Heavy External Brokers & Cloud Browsers for Local Eval Execution
- **What the AI recommended:** Introducing an external Redis/Postgres message broker and a remote cloud browser service (such as Browserbase) immediately in the demo implementation to handle cross-turn pauses.
- **Why I overruled it:** `evals/run.py` starts FreshCart locally on `127.0.0.1:5098`, spawns an isolated OS subprocess per scenario, and requires a fresh browser context per `run()` with `<= 5` setup commands. External cloud browsers cannot reach `127.0.0.1:5098` without tunneling, and external brokers violate the zero-friction local quickstart.
- **Resolution:** Used ephemeral local Playwright Chromium inside `asyncio.TaskGroup` with in-memory `asyncio.Queue` pipes + file-backed `RunJournal` JSONL telemetry (`AGENT_TRACE_DIR`), while keeping the `to_parent`/`to_subagent` and `RunJournal` boundaries clean so Ozyn's multi-pod production webhook tier can swap in **Browserbase Keep-Alive (`connect_over_cdp`)** and Postgres/Redis persistence without rewriting agent logic.
