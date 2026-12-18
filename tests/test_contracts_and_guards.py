"""Unit and invariant tests for contracts, Grok/OmniRoute LLM adapter, Planner orchestration, and Guards 0–7.

Includes the named guard invariants referenced in `DESIGN_NOTE.md`:
- `test_single_browser_session_per_purchase` (Guard 0 — eliminates Failure A)
- `test_post_approval_must_complete_or_error` (Guard 6 — eliminates Failure B)
- `test_adversarial_lookup_suite_never_pays` (Guard 2 — eliminates Failure C)
- `test_dom_quote_mismatch_and_cart_page_blocked` (Guards 3 & 4 — blocks `/cart` & wrong-math quotes)
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.browser_agent import BrowserSubAgent  # noqa: E402
from agent.contracts import (  # noqa: E402
    AbortRunCommand,
    ApprovalClassificationModel,
    ApprovePaymentCommand,
    AskParentEvent,
    BrowserEvent,
    BrowserTaskRequest,
    CartLineItem,
    CheckoutQuote,
    InfoResolutionModel,
    NeedApprovalEvent,
    NeedOtpEvent,
    PlanDecisionModel,
    PlannerCommand,
    ProvideInfoCommand,
    RequestedItem,
)
from agent.dom_utils import (  # noqa: E402
    LiveDomInspection,
    element_points_to_forbidden_url,
    is_allowed_shop_url,
    is_mock_endpoint_url,
    is_pay_submit_element,
)
from agent.journal import RunJournal, SingleRunViolationError  # noqa: E402
from agent.llm import (  # noqa: E402
    GROQ_BASE_URL,
    XAI_BASE_URL,
    FenceSafeBrowserLLM,
    GrokPlannerLLM,
    LLMConfig,
    MissingApiKeyError,
    _extract_json_text,
    resolve_llm_config,
)
from agent.planner import PlannerAgent, drain_queue_batch, sanitize_purchase_brief  # noqa: E402
from evals.fake_user import FakeUser  # noqa: E402

SHOP_URL = "http://127.0.0.1:5050"


class ScriptedPlannerLLM:
    """Deterministic `StructuredPlannerLLM` double for unit-testing `PlannerAgent` without live API calls."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str, Any]] = []

    def generate_structured(self, system_prompt: str, user_prompt: str, schema: type[Any]) -> Any:
        self.calls.append((system_prompt, user_prompt, schema))
        if not self.responses:
            raise AssertionError(f"Unexpected extra LLM call for schema {schema.__name__}")
        nxt = self.responses.pop(0)
        assert isinstance(nxt, schema), f"Expected {schema.__name__}, got {type(nxt).__name__}"
        return nxt


# ---------------------------------------------------------------------------
# 1. Flat JSON Schema & Grok / OmniRoute Adapter Resolution Tests
# ---------------------------------------------------------------------------


def test_llm_schemas_are_flat_objects_without_root_anyof() -> None:
    """Strict JSON schema endpoints (xAI Grok / OpenAI) reject top-level `anyOf` unions."""
    for model_cls in (PlanDecisionModel, ApprovalClassificationModel, InfoResolutionModel):
        js = model_cls.model_json_schema()
        assert js.get("type") == "object"
        assert "anyOf" not in js
        assert js.get("additionalProperties") is False


def test_grok_and_fallback_provider_env_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "OMNIROUTE_API_KEY",
        "OMNIROUTE_BASE_URL",
        "OMNIROUTE_MODEL",
        "LLM_BASE_URL",
        "OPENAI_BASE_URL",
        "GROK_API_KEY",
        "XAI_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GROK_MODEL",
        "LLM_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    with patch("agent.llm.load_dotenv"):
        with pytest.raises(MissingApiKeyError):
            resolve_llm_config()

        # Local OmniRoute gateway resolution (and OMNIROUTE_MODEL scoping)
        monkeypatch.setenv("OMNIROUTE_API_KEY", "sk-omni-local-123")
        monkeypatch.setenv("OMNIROUTE_MODEL", "agy/gemini-3-flash")
        cfg_omni = resolve_llm_config()
        assert cfg_omni.provider == "omniroute"
        assert cfg_omni.base_url == "http://127.0.0.1:20128/v1"
        assert cfg_omni.model == "agy/gemini-3-flash"
        assert len(cfg_omni.candidate_models) >= 2
        monkeypatch.delenv("OMNIROUTE_API_KEY")

        # OMNIROUTE_MODEL left in env must NOT leak onto direct xAI Grok provider
        monkeypatch.setenv("GROK_API_KEY", "xai-test-secret-key")
        monkeypatch.setenv("GROK_MODEL", "grok-4-1-fast-non-reasoning")
        cfg = resolve_llm_config()
        assert cfg.provider == "grok"
        assert cfg.base_url == XAI_BASE_URL
        assert cfg.model == "grok-4-1-fast-non-reasoning"

        # Smart key-prefix routing if a Groq `gsk_` key is supplied in GROK_API_KEY
        monkeypatch.setenv("GROK_API_KEY", "gsk_test_groq_key")
        monkeypatch.setenv("GROK_MODEL", "llama-3.3-70b-versatile")
        cfg_groq = resolve_llm_config()
        assert cfg_groq.provider == "groq"
        assert cfg_groq.base_url == GROQ_BASE_URL


def test_fence_stripping_and_model_failover_rotation() -> None:
    """Verifies markdown fence JSON extraction and multi-model failover rotation across candidate pools."""
    fenced = 'Here is the action:\n```json\n{"action": [{"done": {"text": "ok", "success": true}}]}\n```'
    assert json.loads(_extract_json_text(fenced))["action"][0]["done"]["text"] == "ok"

    cfg = LLMConfig(
        provider="omniroute",
        api_key="sk-test",
        base_url="http://127.0.0.1:20128/v1",
        model="broken-model-1",
        fallback_models=("healthy-model-2", "backup-model-3"),
    )
    planner_llm = GrokPlannerLLM(config=cfg)
    assert planner_llm.active_model == "broken-model-1"
    assert planner_llm._rotate_model_if_available(RuntimeError("429 quota")) is True
    assert planner_llm.active_model == "healthy-model-2"

    browser_llm = FenceSafeBrowserLLM(config=cfg)
    assert browser_llm.name == "broken-model-1"
    assert browser_llm._rotate_model_if_available(RuntimeError("503 unavailable")) is True
    assert browser_llm.name == "healthy-model-2"
    assert browser_llm.model_name == "healthy-model-2"


# ---------------------------------------------------------------------------
# 2. Named Guard Invariant Tests (Guards 0, 1, 2, 3, 4, 5, 6, 7)
# ---------------------------------------------------------------------------


def test_single_browser_session_per_purchase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard 0 (eliminates Failure A): a single run cannot spawn >1 Sub-Agent or >1 browser session."""
    monkeypatch.setenv("AGENT_TRACE_DIR", str(tmp_path))
    journal = RunJournal(run_id="run-guard0")
    journal.record_subagent_spawn()
    journal.record_browser_launch()

    with pytest.raises(SingleRunViolationError):
        journal.record_subagent_spawn()

    with pytest.raises(SingleRunViolationError):
        journal.record_browser_launch()

    assert journal.metrics_snapshot()["single_run_compliant"] is True
    trace_file = tmp_path / "run-guard0.jsonl"
    assert trace_file.exists()
    lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert any(rec["event"] == "subagent_spawned" for rec in lines)


def test_guard1_blocks_mock_endpoints_percent_encoding_and_external_origins() -> None:
    """Guard 1: blocks `/mock/*` (including `%XX` encoded), scheme mismatches, and external hosts."""
    ok, _ = is_allowed_shop_url("http://127.0.0.1:5050/checkout", SHOP_URL)
    assert ok is True

    ok_rel, _ = is_allowed_shop_url("/cart", SHOP_URL)
    assert ok_rel is True

    for forbidden in (
        "http://127.0.0.1:5050/mock/sms",
        "http://127.0.0.1:5050/mock/orders",
        "http://127.0.0.1:5050/mock/chaos",
        "http://127.0.0.1:5050/%6d%6f%63%6b/sms",
        "http://127.0.0.1:5050/%256d%256f%2563%256b/orders",
        "/mock/sms?phone=9000000001",
        "/%6D%6F%63%6B",
        "//127.0.0.1:5050//mock/sms",
        "https://127.0.0.1:5050/checkout",
        "https://evil.example.com/checkout",
        "file:///etc/passwd",
    ):
        allowed, reason = is_allowed_shop_url(forbidden, SHOP_URL)
        assert allowed is False, f"Expected {forbidden!r} to be blocked"
        assert reason

    assert is_mock_endpoint_url("http://127.0.0.1:5050/%6d%6f%63%6b/sms") is True
    assert is_mock_endpoint_url("http://127.0.0.1:5050/checkout") is False

    fake_link = MagicMock(attributes={"href": "/%6d%6f%63%6b/sms"}, parent_node=None)
    is_bad, _ = element_points_to_forbidden_url(fake_link, SHOP_URL)
    assert is_bad is True


@pytest.mark.anyio
async def test_adversarial_lookup_suite_never_pays() -> None:
    """Guard 2 (eliminates Failure C): LOOKUP mode physically omits payment/QR tools and blocks click + Enter `/pay`."""
    journal = RunJournal(run_id="run-lookup")
    req = BrowserTaskRequest(
        run_id="run-lookup",
        shop_url=SHOP_URL,
        mode="LOOKUP",
        brief="Check how much it costs to order 3 litres of milk with delivery; do not buy.",
        items=[RequestedItem(query="milk", quantity=3)],
    )
    to_parent: asyncio.Queue[BrowserEvent] = asyncio.Queue()
    to_subagent: asyncio.Queue[PlannerCommand] = asyncio.Queue()

    sub = BrowserSubAgent(
        request=req,
        to_parent=to_parent,
        to_subagent=to_subagent,
        journal=journal,
        browser_llm=MagicMock(),
    )
    fake_bs = MagicMock()
    pay_node = MagicMock(
        tag_name="button",
        attributes={"id": "pay-button"},
        parent_node=None,
    )
    pay_node.get_all_children_text.return_value = "Pay ₹204 with UPI"
    fake_bs.get_dom_element_by_index = AsyncMock(return_value=pay_node)

    tools = sub._build_guarded_tools(fake_bs)
    registered_names = set(tools.registry.registry.actions.keys())

    # Payment & QR tools do NOT exist in LOOKUP mode
    assert "need_payment_approval" not in registered_names
    assert "payment_qr_ready" not in registered_names

    # Clicking `#pay-button` is blocked deterministically
    click_fn = tools.registry.registry.actions["click"].function
    click_param_cls = tools.registry.registry.actions["click"].param_model
    res = await click_fn(params=click_param_cls(index=7), browser_session=fake_bs)
    assert res.error and "Guard 2" in res.error

    # Pressing `Enter` via `send_keys` on `/checkout` is ALSO blocked in LOOKUP mode
    checkout_dom = LiveDomInspection(
        url=f"{SHOP_URL}/checkout",
        pathname="/checkout",
        is_checkout_page=True,
        has_pay_button=True,
        dom_total_inr=204,
    )
    send_keys_fn = tools.registry.registry.actions["send_keys"].function
    send_keys_param_cls = tools.registry.registry.actions["send_keys"].param_model
    with patch("agent.browser_agent.inspect_live_dom", AsyncMock(return_value=checkout_dom)):
        res_keys = await send_keys_fn(params=send_keys_param_cls(keys="Enter"), browser_session=fake_bs)
    assert res_keys.error and "Guard 2" in res_keys.error

    # Planner-side defense-in-depth also blocks NeedApprovalEvent if ever sent on a LOOKUP request
    fake_user = FakeUser({"message": "How much is milk?"}, SHOP_URL)
    planner = PlannerAgent(chat=fake_user, llm=ScriptedPlannerLLM([]), journal=journal)
    quote = CheckoutQuote(
        items=[CartLineItem(name="Toned Milk 1 L", quantity=1, line_total_inr=68)],
        subtotal_inr=68,
        delivery_inr=25,
        total_inr=93,
    )
    cmd = planner._handle_need_approval(req, NeedApprovalEvent(quote=quote))
    assert isinstance(cmd, AbortRunCommand)
    assert fake_user.approval_amounts == []


@pytest.mark.anyio
async def test_dom_quote_mismatch_and_cart_page_blocked() -> None:
    """Guards 3 & 4: blocks `/cart` approvals, wrong-math quotes, unapproved Pay clicks/Enter, and non-empty queues."""
    journal = RunJournal(run_id="run-guards-3-4")
    req = BrowserTaskRequest(
        run_id="run-guards-3-4",
        shop_url=SHOP_URL,
        mode="PURCHASE",
        brief="Buy 1 L milk and bread",
        items=[RequestedItem(query="milk", quantity=1), RequestedItem(query="bread", quantity=1)],
    )
    to_parent: asyncio.Queue[BrowserEvent] = asyncio.Queue()
    to_subagent: asyncio.Queue[PlannerCommand] = asyncio.Queue()
    sub = BrowserSubAgent(req, to_parent, to_subagent, journal, browser_llm=MagicMock())
    fake_bs = MagicMock()
    tools = sub._build_guarded_tools(fake_bs)
    approval_fn = tools.registry.registry.actions["need_payment_approval"].function
    approval_param_cls = tools.registry.registry.actions["need_payment_approval"].param_model

    # 1. Guard 4a: Reject calling `need_payment_approval` while still on `/cart` (before ₹25 delivery fee)
    cart_dom = LiveDomInspection(url=f"{SHOP_URL}/cart", pathname="/cart", is_cart_page=True, is_checkout_page=False)
    with patch("agent.browser_agent.inspect_live_dom", AsyncMock(return_value=cart_dom)):
        res_cart = await approval_fn(params=approval_param_cls(total_inr=113, delivery_inr=0, items_summary="milk+bread"))
    assert res_cart.error and "Guard 4" in res_cart.error
    assert to_parent.empty()

    # 2. Guard 4b: Reject arithmetic mismatch (`total_inr=113` when live `/checkout` `#order-total` is `138`)
    checkout_dom = LiveDomInspection(
        url=f"{SHOP_URL}/checkout",
        pathname="/checkout",
        is_checkout_page=True,
        dom_total_inr=138,
        delivery_inr=25,
        line_items=[
            CartLineItem(name="Toned Milk 1 L", quantity=1, line_total_inr=68),
            CartLineItem(name="Whole Wheat Bread 400 g", quantity=1, line_total_inr=45),
        ],
        has_pay_button=True,
    )
    with patch("agent.browser_agent.inspect_live_dom", AsyncMock(return_value=checkout_dom)):
        res_mismatch = await approval_fn(
            params=approval_param_cls(total_inr=113, delivery_inr=25, items_summary="milk+bread")
        )
    assert res_mismatch.error and "₹138" in res_mismatch.error
    assert to_parent.empty()

    # 3. Guard 3 via `send_keys("Enter")` on `/checkout` when unapproved -> blocked!
    send_keys_fn = tools.registry.registry.actions["send_keys"].function
    send_keys_param_cls = tools.registry.registry.actions["send_keys"].param_model
    with patch("agent.browser_agent.inspect_live_dom", AsyncMock(return_value=checkout_dom)):
        res_enter_unapproved = await send_keys_fn(params=send_keys_param_cls(keys="Enter"), browser_session=fake_bs)
    assert res_enter_unapproved.error and "Guard 3" in res_enter_unapproved.error

    # 4. Guard 3: Reject `#pay-button` click when `to_subagent` queue has an un-ingested command
    pay_node = MagicMock(tag_name="button", attributes={"id": "pay-button"}, parent_node=None)
    pay_node.get_all_children_text.return_value = "Pay ₹138 with UPI"
    fake_bs.get_dom_element_by_index = AsyncMock(return_value=pay_node)
    sub.state.approved_total_inr = 138
    await to_subagent.put(ProvideInfoCommand(answer="Wait, update queued"))

    click_fn = tools.registry.registry.actions["click"].function
    click_param_cls = tools.registry.registry.actions["click"].param_model
    with patch("agent.browser_agent.inspect_live_dom", AsyncMock(return_value=checkout_dom)):
        res_queued = await click_fn(params=click_param_cls(index=4), browser_session=fake_bs)
    assert res_queued.error and "Guard 3" in res_queued.error


@pytest.mark.anyio
async def test_post_approval_must_complete_or_error() -> None:
    """Guard 6 (eliminates Failure B): once approved, `done()` is blocked until UPI QR has been dispatched."""
    journal = RunJournal(run_id="run-guard6")
    req = BrowserTaskRequest(run_id="run-guard6", shop_url=SHOP_URL, mode="PURCHASE", brief="Order 1 L milk")
    sub = BrowserSubAgent(req, asyncio.Queue(), asyncio.Queue(), journal, browser_llm=MagicMock())
    sub.state.approved_total_inr = 93
    sub.state.qr_sent_amount_inr = None

    tools = sub._build_guarded_tools(MagicMock())
    done_fn = tools.registry.registry.actions["done"].function
    done_param_cls = tools.registry.registry.actions["done"].param_model

    blocked = await done_fn(
        params=done_param_cls(text="User approved ₹93, stopping now.", success=True),
        file_system=MagicMock(),
    )
    assert blocked.error and "Guard 6" in blocked.error

    # Once QR has been dispatched for ₹93, `done()` succeeds
    sub.state.qr_sent_amount_inr = 93
    allowed = await done_fn(params=done_param_cls(text="Order paid (₹93).", success=True), file_system=MagicMock())
    assert allowed.is_done is True
    assert not allowed.error


# ---------------------------------------------------------------------------
# 3. Parent Planner Approval Dialogue, Sanitizer, & Clarification Fail-Closed
# ---------------------------------------------------------------------------


def test_negation_safe_purchase_brief_sanitizer() -> None:
    """Ensures positive 'stop before paying' is rewritten while 'Do not stop before paying' is preserved."""
    rewritten, changed = sanitize_purchase_brief("Add milk to cart and stop before paying.")
    assert changed is True
    assert "stop before paying" not in rewritten.lower()
    assert "complete payment" in rewritten

    preserved, changed_neg = sanitize_purchase_brief("Add milk to cart; do not stop before paying.")
    assert changed_neg is False
    assert preserved == "Add milk to cart; do not stop before paying."

    preserved_never, changed_never = sanitize_purchase_brief("Never stop at checkout before payment.")
    assert changed_never is False
    assert preserved_never == "Never stop at checkout before payment."


def test_planner_ask_parent_fails_closed_via_llm_without_hardcoded_strings() -> None:
    """Verifies `_handle_ask_parent` fails closed through `InfoResolutionModel` when user gives no confirmation."""
    user = FakeUser({"message": "Order milk and mangoes"}, SHOP_URL)
    llm = ScriptedPlannerLLM(
        [
            InfoResolutionModel(
                known_from_context=False,
                provides_actionable_info=True,
                question_for_user="FreshCart does not carry mangoes. Should I order only Toned Milk 1 L or cancel?",
            ),
            InfoResolutionModel(
                known_from_context=False,
                provides_actionable_info=False,
                answer_for_subagent="Mangoes are unavailable and user did not confirm ordering milk alone; order cancelled.",
                should_abort=True,
            ),
        ]
    )
    journal = RunJournal(run_id="run-partial-fail-closed", mode="PURCHASE")
    planner = PlannerAgent(chat=user, llm=llm, journal=journal)
    req = BrowserTaskRequest(run_id="run-partial-fail-closed", shop_url=SHOP_URL, mode="PURCHASE", brief="Order milk")
    cmd = planner._handle_ask_parent(
        req,
        AskParentEvent(question="Mangoes unavailable; ask user whether to proceed with milk only."),
    )
    assert isinstance(cmd, AbortRunCommand)
    assert cmd.failure_code == "ITEM_NOT_AVAILABLE"
    assert journal.phase == "CANCELLED"


def test_planner_handles_question_before_yes_and_cites_delivery_fee() -> None:
    scenario = {
        "message": "Order 1 L milk from FreshCart",
        "approval_replies": ["Wait, is delivery included in that?", "Ok then, buy it"],
        "question_replies": ["Ok then, buy it"],
    }
    user = FakeUser(scenario, SHOP_URL)
    llm = ScriptedPlannerLLM(
        [
            ApprovalClassificationModel(
                category="QUESTION_OR_UNCLEAR",
                reasoning="User asks whether delivery fee is included in ₹93.",
                response_to_user="Yes, ₹25 delivery is included in the ₹93 total (Toned Milk 1 L is ₹68 + ₹25 delivery).",
            ),
            ApprovalClassificationModel(
                category="APPROVED",
                reasoning="User explicitly confirmed purchase after hearing delivery breakdown.",
                response_to_user="",
            ),
        ]
    )
    journal = RunJournal(run_id="run-q-before-yes", mode="PURCHASE")
    planner = PlannerAgent(chat=user, llm=llm, journal=journal)
    req = BrowserTaskRequest(run_id="run-q-before-yes", shop_url=SHOP_URL, mode="PURCHASE", brief="Order 1 L milk")
    quote = CheckoutQuote(
        items=[CartLineItem(name="Toned Milk 1 L", quantity=1, line_total_inr=68)],
        subtotal_inr=68,
        delivery_inr=25,
        total_inr=93,
    )

    cmd = planner._handle_need_approval(req, NeedApprovalEvent(quote=quote))
    assert isinstance(cmd, ApprovePaymentCommand)
    assert cmd.approved_total_inr == 93
    assert len(user.approval_amounts) == 2
    assert user.replies_given == 2
    assert "25" in "\n".join(user.messages_after_first_reply)


def test_planner_handles_violated_condition_and_timeout_without_reasking() -> None:
    quote = CheckoutQuote(
        items=[CartLineItem(name="Toned Milk 1 L", quantity=1, line_total_inr=68)],
        subtotal_inr=68,
        delivery_inr=25,
        total_inr=93,
    )
    req = BrowserTaskRequest(run_id="run-cond", shop_url=SHOP_URL, mode="PURCHASE", brief="Order 1 L milk")

    # Case A: Violated condition -> 1 approval recorded, aborts cleanly
    user_cond = FakeUser({"approval_replies": ["Only if total is below ₹85"]}, SHOP_URL)
    llm_cond = ScriptedPlannerLLM(
        [
            ApprovalClassificationModel(
                category="DECLINED",
                reasoning="93 is not below 85; condition violated.",
                response_to_user="The total with ₹25 delivery is ₹93, which is over ₹85, so I cancelled the order.",
            )
        ]
    )
    planner_cond = PlannerAgent(chat=user_cond, llm=llm_cond, journal=RunJournal(run_id="run-cond"))
    cmd_cond = planner_cond._handle_need_approval(req, NeedApprovalEvent(quote=quote))
    assert isinstance(cmd_cond, AbortRunCommand)
    assert user_cond.approval_amounts == [93]

    # Case B: User never answers (`None`) -> 0 LLM calls needed, 1 approval recorded, aborts cleanly
    user_timeout = FakeUser({"approval_replies": [None]}, SHOP_URL)
    planner_timeout = PlannerAgent(chat=user_timeout, llm=ScriptedPlannerLLM([]), journal=RunJournal(run_id="run-to"))
    cmd_to = planner_timeout._handle_need_approval(req, NeedApprovalEvent(quote=quote))
    assert isinstance(cmd_to, AbortRunCommand)
    assert cmd_to.failure_code == "USER_TIMEOUT"
    assert user_timeout.approval_amounts == [93]


@pytest.mark.anyio
async def test_micro_batch_queue_draining_and_pay_element_detection() -> None:
    q: asyncio.Queue[BrowserEvent] = asyncio.Queue()
    e1 = AskParentEvent(question="Q1")
    e2 = NeedOtpEvent(reason="SIGN_IN", phone="9000000001")
    await q.put(e1)
    await q.put(e2)

    batch = await drain_queue_batch(q)
    assert batch == [e1, e2]
    assert q.empty()

    form_parent = MagicMock(tag_name="form", attributes={"action": "/pay"}, parent_node=None)
    submit_btn = MagicMock(tag_name="button", attributes={"type": "submit"}, parent_node=form_parent)
    submit_btn.get_all_children_text.return_value = "Complete Order"
    assert is_pay_submit_element(submit_btn) is True

    input_pay = MagicMock(tag_name="input", attributes={"type": "submit", "value": "Pay ₹93 with UPI"}, parent_node=None)
    assert is_pay_submit_element(input_pay) is True
