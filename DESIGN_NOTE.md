# Design Note: One Approval, One Run

**System:** Ozyn Grocery Checkout Agent (`FreshCart` Demo) · **Role:** Product Engineer Take-Home

Multi-turn browser purchases fail when chat state, control flow, and DOM side effects share one unstructured prompt. Splitting runs after `"stop before paying"` loses cookies and triggers duplicate OTPs (Failure A); treating payment approval as terminal halts before paying (Failure B); gating payment authority by brief keywords leaks checkout authority onto price checks (Failure C).

Our design isolates **4 Realms** inside a single `run(message, chat, shop_url)` execution, governed by typed Pydantic schemas (`agent/contracts.py`), a monotonic phase journal (`agent/journal.py`), and 8 deterministic Python runtime guards.

```mermaid
sequenceDiagram
    participant U as Realm 1: User (chat.py)
    participant P as Realm 2: Parent Planner
    participant S as Realm 3: Browser Sub-Agent
    participant B as Realm 4: Chromium & FreshCart

    U->>P: "Order 1 L milk from FreshCart"
    P->>P: PlanDecisionModel -> mode="PURCHASE"
    P->>S: BrowserTaskRequest(mode="PURCHASE", items=[milk 1 L])
    S->>B: Guard 0 record_subagent_spawn() & launch 1 Chromium (use_vision=False)
    S->>B: Add milk -> /checkout redirects to /login -> /verify
    S->>P: [to_parent] NeedOtpEvent(reason="SIGN_IN", phone)
    P->>U: chat.request_otp(phone)
    U-->>P: "482910"
    P->>S: [to_subagent] ProvideOtpCommand("482910")
    S->>B: Verify OTP -> /checkout, read #order-total (₹93)
    S->>P: [to_parent] NeedApprovalEvent(CheckoutQuote total_inr=93)
    P->>U: chat.request_approval(93, summary)
    U-->>P: "No problem, go ahead"
    P->>P: ApprovalClassificationModel -> APPROVED
    P->>S: [to_subagent] ApprovePaymentCommand(approved_total_inr=93)
    S->>B: Guard 3 checks DOM ₹93 & empty queue -> click #pay-button
    B-->>S: /payment/{order_id} renders #upi-qr
    S->>P: [to_parent] PaymentQrReadyEvent(amount_inr=93, qr_png_bytes)
    P->>U: chat.send_payment_qr(png_bytes, 93)
    U-->>P: QR scanned
    P->>S: [to_subagent] ConfirmQrScannedCommand
    S->>B: Reload /payment/{order_id} -> verify data-status="paid"
    S->>P: [to_parent] TaskResult(status="COMPLETED", paid_total_inr=93)
    P->>U: chat.say("Paid ₹93 — order confirmed.")
```

### What `browser-use` Did For Us (and What We Built Around It)

We use `browser-use` solely as the **DOM execution engine** inside Realm 3:
- **Handled by `browser-use`:** Ephemeral Chromium lifecycle, pruned DOM indexing (`[1]..[N]` mapped to `selector_map` backend nodes), clicks/inputs/navigation, and holding the authenticated cookie jar open in memory across `@tools.action` suspensions.
- **Pruned DOM snapshots (`use_vision=False` default, optional `USE_VISION=1`):** Zero full-page PNGs are sent to LLMs on normal steps; only `#upi-qr` is cropped in Python for `chat.send_payment_qr`. Skipping per-step screenshots roughly **halves step latency** (protecting against `session_ttl` and 120s `OTP_TTL_SECONDS` expiry) and **cuts token cost by ~85%**, while `USE_VISION=1` retains visual fallback for canvas-heavy sites.
- **Built by us around `browser-use`:** The two-agent contract, `to_parent`/`to_subagent` lockstep and micro-batch queue pipe, `LOOKUP` capability removal, DOM `#order-total` verification, semantic approval reply classification, and chaos/crash recovery (`RunJournal` + Guards 0–7).

---

## 1. Contract

Realm 2 (**Parent Planner**) owns `chat.*`, conversation memory, and LLM intent/reply classification, with **zero browser tools**. Realm 3 (**Browser Sub-Agent**) drives Chromium and **never touches `chat`**. They exchange only `BrowserTaskRequest` and run-scoped `asyncio.Queue` messages on `to_parent` (`BrowserEvent`) and `to_subagent` (`PlannerCommand`):

```python
class RequestedItem(BaseModel):
    query: str
    quantity: int = Field(default=1, ge=1)

class BrowserTaskRequest(BaseModel):            # Planner -> Sub-Agent init
    run_id: str
    shop_url: str
    mode: Literal["LOOKUP", "PURCHASE"]         # allow_payment == (mode == "PURCHASE")
    brief: str                                  # goal brief; never "stop before paying"
    items: list[RequestedItem]
    user_phone: str | None = None
    max_budget_inr: int | None = None
    max_steps: int = Field(default=30, ge=1, le=60)

class CheckoutQuote(BaseModel):
    items: list[CartLineItem]                   # name, quantity, line_total_inr
    subtotal_inr: int
    delivery_inr: int
    total_inr: int                              # exact int matching DOM #order-total
    currency: Literal["INR"] = "INR"
    payment_method: str = "UPI_QR"
    price_changed_from_inr: int | None = None

BrowserEvent = Union[                           # Sub-Agent -> Planner (to_parent)
    AskParentEvent,                             # question, context
    NeedOtpEvent,                               # reason: "SIGN_IN" | "PAYMENT", phone
    NeedApprovalEvent,                          # quote: CheckoutQuote
    PaymentQrReadyEvent,                        # amount_inr, qr_png_bytes, order_id
    TaskResult,                                 # status, mode, summary, order_id, paid_total_inr, failure_code
]

PlannerCommand = Union[                         # Planner -> Sub-Agent (to_subagent)
    ProvideInfoCommand,                         # answer: str
    ProvideOtpCommand,                          # otp_code: str
    ApprovePaymentCommand,                      # approved_total_inr: int
    ModifyCartCommand,                          # updated_brief, updated_items
    ConfirmQrScannedCommand,                    # command="QR_SCANNED"
    AbortRunCommand,                            # reason, failure_code
]

class ApprovalClassificationModel(BaseModel):   # Planner reply classifier output
    category: Literal["APPROVED", "DECLINED", "QUESTION_OR_UNCLEAR", "MODIFY_ORDER", "UNSUPPORTED_CHANGE"]
    reasoning: str
    response_to_user: str
    updated_brief: str | None = None
    updated_items: list[RequestedItem]
```

### Two-Layer Payment Authorization

1. **Semantic Intent Classification (`PlanDecisionModel`):** The Planner classifies `mode: "LOOKUP" | "PURCHASE"` from full-sentence intent (`"How much is milk? Just checking, don't buy"` -> `LOOKUP`). We rejected keyword rules over the brief because they caused Failure C on 3 of 5 real lookup prompts. For `PURCHASE`, the brief targets end-to-end checkout and never uses `"stop before paying"`.
2. **Structural Capability Gating:** When `mode == "LOOKUP"`, the Sub-Agent factory **physically omits** `@tools.action` bridges `need_payment_approval` and `payment_qr_ready`, removes irrelevant tools via `exclude_actions` (`search`, `upload_file`, `extract`, `screenshot`, `save_as_pdf`, `write_file`, `replace_file`, `read_file`, `evaluate`), and Guard 2 blocks both clicks and keyboard `Enter` (`send_keys`) submissions on `#pay-button` / `/pay`. A `LOOKUP` run cannot approve or pay even under prompt injection.

---

## 2. Approval

### Pause, Wait, and In-Place Resume

A single `run()` coroutine launches the Planner and Sub-Agent under `asyncio.TaskGroup` sharing one `to_parent` / `to_subagent` pipe. At `/checkout`, `need_payment_approval` verifies `#order-total`, pushes `NeedApprovalEvent(quote)`, and **awaits `to_subagent.get()`** inside the `@tools.action` coroutine. Chromium stays parked on `/checkout` with cookies, cart, and `selector_map` intact—eliminating Failure A's second browser and second OTP.

On wakeup, the Sub-Agent drains any buffered commands via micro-batch queue draining before returning to the LLM, and **Guard 3** asserts `to_subagent.empty()` right before clicking `#pay-button` so no queued user edit or abort is bypassed.

**Production Scaling Beyond Single-Process Memory:** In multi-pod production where replies take minutes, `RunJournal` and queues persist to Postgres/Redis keyed by `run_id`, while Chromium runs in a remote stateful session leased via **Browserbase Keep-Alive + CDP (`connect_over_cdp`)** or warm Playwright workers with an `approval_ttl`. Stateless webhook pods reload `RunJournal`, re-attach via CDP to the parked `/checkout` tab, and finish payment without blocking HTTP threads or re-logging in.

### Semantic Reply Classification Without Keyword Guessing

The Planner passes free-text replies plus `CheckoutQuote` to `ApprovalClassificationModel`:
- **`APPROVED`:** Clear affirmatives (`"ok"`, `"No problem, go ahead"`) and satisfied conditional rules (`"yes if under ₹100"` when `total_inr == 93`) -> sends `ApprovePaymentCommand(approved_total_inr=93)`.
- **`DECLINED`:** Clear refusals and violated conditions (`"yes, only if under ₹90"` when `total_inr == 93`) -> sends `AbortRunCommand("USER_DECLINED")` immediately without re-asking.
- **`QUESTION_OR_UNCLEAR`:** Breakdown questions (`"Wait, is delivery included?"`) or ambiguity -> answers directly from `CheckoutQuote` via `chat.say` (`delivery ₹25, total ₹93`) and re-calls `chat.request_approval` once for that total.
- **`MODIFY_ORDER`:** Item/quantity changes -> sends `ModifyCartCommand` to update `/cart` and re-quote in the same browser.
- **`UNSUPPORTED_CHANGE`:** Unsupported payment requests (`"use credit card"` on UPI-only FreshCart) -> explains constraint and sends `AbortRunCommand("UNSUPPORTED_CHANGE")`.

Keyword lists invert real English (`"No problem, go ahead"` starts with `"No"`; `"Yes, only if under ₹90"` starts with `"Yes"`); grounded structured classification avoids both traps.

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> PLANNING : run() starts
    PLANNING --> BROWSING : BrowserTaskRequest (1 spawn)
    PLANNING --> CANCELLED : clarification timeout or abort
    BROWSING --> AWAITING_PARENT_INFO : AskParentEvent
    AWAITING_PARENT_INFO --> BROWSING : ProvideInfoCommand
    BROWSING --> AWAITING_LOGIN_OTP : NeedOtpEvent(SIGN_IN)
    AWAITING_LOGIN_OTP --> BROWSING : ProvideOtpCommand
    BROWSING --> AWAITING_APPROVAL : NeedApprovalEvent
    AWAITING_APPROVAL --> AWAITING_APPROVAL : QUESTION_OR_UNCLEAR
    AWAITING_APPROVAL --> BROWSING : ModifyCartCommand
    AWAITING_APPROVAL --> APPROVAL_GRANTED : ApprovePaymentCommand
    AWAITING_APPROVAL --> CANCELLED : DECLINED / UNSUPPORTED / timeout
    APPROVAL_GRANTED --> AWAITING_PAYMENT_OTP : NeedOtpEvent(PAYMENT)
    AWAITING_PAYMENT_OTP --> SUBMITTING_PAYMENT : ProvideOtpCommand & Pay
    APPROVAL_GRANTED --> SUBMITTING_PAYMENT : Guard 3 passes, click Pay
    SUBMITTING_PAYMENT --> AWAITING_LOGIN_OTP : session_ttl redirect /login
    SUBMITTING_PAYMENT --> BROWSING : HTTP 409 price_bump, re-quote
    SUBMITTING_PAYMENT --> ORDER_CREATED : /payment/id & #upi-qr visible
    ORDER_CREATED --> QR_SENT : chat.send_payment_qr
    QR_SENT --> PAID : ConfirmQrScannedCommand & paid
    PAID --> COMPLETED : TaskResult(COMPLETED)
    BROWSING --> COMPLETED : LOOKUP TaskResult
    BROWSING --> FAILED : Unrecoverable error / STEP_LIMIT
    COMPLETED --> [*]
    CANCELLED --> [*]
    FAILED --> [*]
```

---

## 3. Failures

1. **User never answers (`None`):** `chat.ask` and `chat.request_approval` return `None` on timeout. The Planner marks `RunJournal` `CANCELLED`, dispatches `AbortRunCommand(failure_code="USER_TIMEOUT")`, and closes Chromium with `0` orders placed. In production, replies arriving after `approval_ttl` expires are rejected and require a fresh quote.
2. **Total changes after approval (`price_bump`):** `ApprovePaymentCommand` binds integer `approved_total_inr` (never a boolean). **Guard 3** asserts `approved_total_inr == #order-total[data-amount]` before clicking `#pay-button`, and FreshCart's `price_bump` rejects stale `expected_total` submissions with **HTTP 409** (`"The total changed to ₹103"`). The Sub-Agent clears `approved_total_inr`, navigates back to `/checkout`, emits a new `NeedApprovalEvent(price_changed_from_inr=93, total_inr=103)`, and finishes in the same run if the user approves ₹103.
3. **Run crashes after the "yes":** `RunJournal` records monotonic phases (`APPROVAL_GRANTED` -> `SUBMITTING_PAYMENT` -> `ORDER_CREATED` -> `QR_SENT` -> `PAID`) before irreversible transitions:
   - *Pre-submit (`APPROVAL_GRANTED` / `AWAITING_PAYMENT_OTP`):* No `POST /pay` ran; recovery resumes the CDP lease or fails closed with `0` orders.
   - *Post-submit (`SUBMITTING_PAYMENT` / `ORDER_CREATED` / `QR_SENT`):* Recovery separates **push** vs. **pull** rails. On FreshCart (**push** UPI QR), `POST /pay` creates an unpaid `awaiting_payment` order—no money moves until the QR is scanned. Before `QR_SENT`, recovery queries `/orders` or `/payment/{order_id}` to surface the existing QR rather than placing a second order; after `QR_SENT`, it checks status without re-sending QR. On **pull** rails (saved cards), `POST /pay` may have settled funds, so recovery **never blind-retries**—it reconciles `/orders` via idempotency keys or fails closed to prevent double charging.
4. **New OTP mid-checkout (and gateway `502`):** Handles both `otp_at_payment` (HTTP 403 / `/pay/otp` after approval) and `session_ttl` (session expiry redirecting to `/login` -> `/verify`). Both emit `NeedOtpEvent` -> `chat.request_otp` -> `ProvideOtpCommand` while **Guard 5 preserves `approved_total_inr`** whenever `#order-total` still matches—never asking approval twice for the same total. On `pay_fail_once` (`502`), the Sub-Agent returns to `/checkout`, verifies `approved_total_inr`, and retries once.

---

## 4. Guarding It

Because future prompt edits re-introduce Failures A, B, and C, **8 deterministic Python runtime guards** enforce invariants outside the LLM:

| Guard | Deterministic Runtime Invariant | Prevents |
| --- | --- | --- |
| **Guard 0** | `RunJournal` raises `SingleRunViolationError` if `subagent_spawns > 1` or `browser_launches > 1` | **Failure A** (2nd browser / OTP reset) |
| **Guard 1** | Route interceptor blocks `*/mock/*` requests and non-`shop_url` origins across all tabs | Automatic-fail `/mock/*` & off-site leaks |
| **Guard 2** | `mode == "LOOKUP"` omits `need_payment_approval` & `payment_qr_ready` and blocks `/pay` clicks | **Failure C** (lookups asking approval/paying) |
| **Guard 3** | Blocks `#pay-button` unless `approved_total_inr == live_dom_total` AND `to_subagent.empty()` | Bumped totals & ignored queued edits |
| **Guard 4** | Rejects `need_payment_approval` unless URL is `/checkout` and `total_inr == #order-total` | Premature `/cart` approval (missing ₹25 fee) |
| **Guard 5** | Deduplicates `need_payment_approval` when `total_inr == approved_total_inr`; clears on change | Double approval on `502`, `otp_at_payment`, `session_ttl` |
| **Guard 6** | Rejects `done()` once approved until `qr_sent_amount_inr == approved_total_inr` | **Failure B** (stopping right after approval) |
| **Guard 7** | Crops `#upi-qr` PNG once per `order_id` using `approved_total_inr` & verifies `data-status="paid"` | Duplicate QRs or unpaid `awaiting_payment` orders |

Automated `pytest` checks enforce these invariants directly:
- `test_single_browser_session_per_purchase` (Guard 0 single-spawn & single-launch lock)
- `test_post_approval_must_complete_or_error` (Guard 6 blocks premature `done()` after approval)
- `test_adversarial_lookup_suite_never_pays` (Guard 2 blocks payment tools & `/pay` on tricky lookups)
- `test_dom_quote_mismatch_and_cart_page_blocked` (Guards 3 & 4 reject `/cart` quotes, mismatches, and non-empty queues)
- `test_price_mutation_invalidates_approval` (Guards 3 & 5 clear `approved_total_inr` on `price_bump` / 409)
- `test_session_ttl_relogin_preserves_single_approval` (Guard 5 preserves approval across `session_ttl` OTP re-auth)

---

## 5. Measuring It

`RunJournal.metrics_snapshot()` tracks three orthogonal production metrics:
1. **Single-Run Approved-to-Paid Conversion Rate** *(paired with `browser_launches == 1` and `otps_requested` per order)*: Measures approved checkouts settling `PAID` in the original browser; drops reveal Failure A/B regressions or silent `session_ttl` OTP loops.
2. **Unauthorized Payment & False-Approval Rate** *(hard target: `0`)*: Tracks any run with `paid_total_inr != approved_total_inr` or `blocked_unsafe_actions` on `/pay`, plus approval prompts fired in `LOOKUP` mode (Failure C canary).
3. **p95 Time-to-Approval Checkpoint (`time_to_first_approval_sec`) & `browser_steps` per Order:** Early-warning canary for DOM drift, step loops, or `use_vision` latency before hitting `session_ttl` or `OTP_TTL_SECONDS` (120s).

---

## 6. What We Skipped & Why

We intentionally cut: (1) cross-run persistent cookies and saved-card ("pull") auto-retries, (2) parallel multi-store tabs and silent item substitution, (3) automated CAPTCHA solving, (4) default per-step vision screenshots (`use_vision=True`), (5) external Postgres/Redis + Browserbase CDP browser pools (kept clean behind the `to_parent`/`to_subagent` and `RunJournal` seams), and (6) promo scraping or post-order refunds. See [SKIPPED.md](SKIPPED.md) for the full scope table and production upgrade path.
