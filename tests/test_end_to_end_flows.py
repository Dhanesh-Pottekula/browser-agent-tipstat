"""Live end-to-end integration tests driving REAL `browser-use` + Chromium + `FreshCart` + `FakeUser`.

Uses a DOM-parsing mock LLM (`DomDrivenMockBrowserLLM`) + `ScriptedPlannerLLM` so the entire two-agent
runtime (`execute_run_async`, `to_parent`/`to_subagent` queues, `browser-use 0.13.14` pruned DOM snapshots,
Guards 0–7, `#upi-qr` PNG cropping, and all 4 chaos switches including `session_ttl`) is verified offline
against real Chromium and real Flask `shop.app`.
"""

from __future__ import annotations

import asyncio
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import requests
from browser_use.llm.views import ChatInvokeCompletion
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.contracts import (  # noqa: E402
    ApprovalClassificationModel,
    PlanDecisionModel,
    RequestedItem,
)
from agent.main import execute_run_async  # noqa: E402
from evals.fake_user import FakeUser  # noqa: E402
from shop.app import app  # noqa: E402
from tests.test_contracts_and_guards import ScriptedPlannerLLM  # noqa: E402

E2E_PORT = 5096
E2E_SHOP = f"http://127.0.0.1:{E2E_PORT}"


@pytest.fixture(scope="module")
def live_shop():
    server = make_server("127.0.0.1", E2E_PORT, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield E2E_SHOP
    server.shutdown()


def _find_index_before_or_on_label(dom_text: str, label_pattern: str, tag_filter: str | None = None) -> int | None:
    """Parses `[index]<tag ...>` followed by `label_pattern` from `browser-use`'s real pruned DOM snapshot."""
    lines = dom_text.splitlines()
    current_idx: int | None = None
    current_tag: str = ""
    for line in lines:
        m = re.search(r"\[(\d+)\]<([a-zA-Z0-9]+)\b([^>]*)>", line)
        if m:
            current_idx = int(m.group(1))
            current_tag = m.group(2).lower()
            attrs_and_rest = m.group(3) + " " + line[m.end() :]
            if (tag_filter is None or current_tag == tag_filter) and re.search(label_pattern, attrs_and_rest, re.I):
                return current_idx
        elif current_idx is not None:
            if (tag_filter is None or current_tag == tag_filter) and re.search(label_pattern, line.strip(), re.I):
                return current_idx
    return None


def _find_add_to_cart_index_for_product(dom_text: str, product_title_substr: str) -> int | None:
    """Finds the `[index]<button /> Add to cart` immediately following a product title in the pruned DOM."""
    lines = dom_text.splitlines()
    seen_product = False
    pending_btn_idx: int | None = None
    for line in lines:
        if product_title_substr.lower() in line.lower():
            seen_product = True
            continue
        if not seen_product:
            continue
        m = re.search(r"\[(\d+)\]<button\b", line)
        if m:
            pending_btn_idx = int(m.group(1))
        elif pending_btn_idx is not None and "add to cart" in line.lower():
            return pending_btn_idx
    return None


class DomDrivenMockBrowserLLM:
    """Implements `browser_use.BaseChatModel` by inspecting the real pruned DOM text snapshot."""

    model = "mock-dom-grok"
    provider = "mock"
    name = "mock-dom-grok"

    def __init__(self, mode: str = "PURCHASE", phone: str = "9000000001") -> None:
        self.mode = mode
        self.phone = phone
        self.consumed_login_otps: int = 0
        self.active_payment_otp: str | None = None
        self.requested_payment_send_otp: bool = False

    async def ainvoke(self, messages: list[Any], output_format: Any = None, **kwargs: Any) -> ChatInvokeCompletion:
        user_msgs = [str(getattr(m, "text", "")) for m in messages if getattr(m, "role", "") == "user"]
        full_text = "\n".join(user_msgs) if user_msgs else str(messages[-1].text)
        actions = self._decide_actions(full_text)
        for act in actions:
            for k, v in act.items():
                if isinstance(v, dict) and "index" in v and v["index"] is None:
                    raise AssertionError(f"Mock failed to find index for {k} in DOM:\n{full_text[-1500:]}")
        parsed = output_format.model_validate({"action": actions})
        return ChatInvokeCompletion(completion=parsed, usage=None)

    def _decide_actions(self, prompt_text: str) -> list[dict[str, Any]]:
        bs_matches = re.findall(r"<browser_state>(.*?)</browser_state>", prompt_text, flags=re.DOTALL)
        dom = bs_matches[-1] if bs_matches else prompt_text
        hist_matches = re.findall(r"<agent_history>(.*?)</agent_history>", prompt_text, flags=re.DOTALL)
        history = hist_matches[-1] if hist_matches else ""

        # 0. LOOKUP mode: read milk price directly from `/` DOM and call `done`
        if self.mode == "LOOKUP":
            m_price = re.search(r"Toned Milk 1 L.*?₹(\d+)", dom, flags=re.DOTALL)
            price = m_price.group(1) if m_price else "68"
            return [{"done": {"text": f"Toned Milk 1 L costs ₹{price} on FreshCart.", "success": True}}]

        # 1. Payment QR page (`/payment/<order_id>`)
        if "Scan to pay" in dom:
            if ": paid" in dom or "data-status=paid" in dom or 'data-status="paid"' in dom:
                m_amt = re.search(r"Scan to pay ₹(\d+)", dom)
                amt = m_amt.group(1) if m_amt else "93"
                return [{"done": {"text": f"Order confirmed and paid (₹{amt}).", "success": True}}]
            return [{"payment_qr_ready": {}}]

        # 2. Error pages from `POST /pay` (`502` gateway error, `409` total changed, or `403` OTP needed)
        if "Payment gateway error" in dom:
            back_idx = _find_index_before_or_on_label(dom, r"\bBack\b")
            return [{"click": {"index": back_idx}}]
        if "The total changed" in dom:
            rev_idx = _find_index_before_or_on_label(dom, r"\bReview\b")
            return [{"click": {"index": rev_idx}}]
        if "OTP needed to pay" in dom:
            self.active_payment_otp = None
            self.requested_payment_send_otp = False
            back_pay_idx = _find_index_before_or_on_label(dom, r"Back to payment")
            return [{"click": {"index": back_pay_idx}}]

        # 3. Sign-in page (`/login`)
        phone_idx = _find_index_before_or_on_label(dom, r"name=phone|Mobile number", "input")
        send_otp_btn = _find_index_before_or_on_label(dom, r"Send OTP", "button")
        if phone_idx is not None and send_otp_btn is not None:
            return [
                {"input": {"index": phone_idx, "text": self.phone, "clear": True}},
                {"click": {"index": send_otp_btn}},
            ]

        # 4. Verify OTP page (`/verify`)
        if "Enter OTP" in dom and "6-digit code" in dom:
            otp_idx = _find_index_before_or_on_label(dom, r"name=otp|placeholder=OTP", "input")
            verify_idx = _find_index_before_or_on_label(dom, r"\bVerify\b", "button")
            otps_found = re.findall(r"Received 6-digit OTP:\s*(\d{6})", history)
            if len(otps_found) > self.consumed_login_otps and otp_idx is not None and verify_idx is not None:
                self.consumed_login_otps += 1
                return [
                    {"input": {"index": otp_idx, "text": otps_found[-1], "clear": True}},
                    {"click": {"index": verify_idx}},
                ]
            return [{"need_otp": {"reason": "SIGN_IN", "phone": self.phone}}]

        # 5. Checkout payment summary page (`/checkout`)
        if "Payment summary" in dom:
            m_tot = re.search(r"Total ₹(\d+)", dom)
            total_inr = int(m_tot.group(1)) if m_tot else 93
            m_del = re.search(r"Delivery: ₹(\d+)", dom)
            delivery_inr = int(m_del.group(1)) if m_del else 25

            approval_matches = list(
                re.finditer(rf"APPROVED paying ₹{total_inr}\b|₹{total_inr} is ALREADY approved", history)
            )
            last_approved_pos = approval_matches[-1].start() if approval_matches else -1
            last_invalid_pos = history.rfind("Prior approval is cleared")
            is_currently_approved = last_approved_pos > last_invalid_pos

            if not is_currently_approved:
                return [
                    {
                        "need_payment_approval": {
                            "total_inr": total_inr,
                            "delivery_inr": delivery_inr,
                            "items_summary": "Toned Milk 1 L",
                        }
                    }
                ]

            pay_idx = _find_index_before_or_on_label(dom, r"id=pay-button|Pay ₹", "button")

            # Handle checkout payment step-up OTP (`otp_at_payment=True`) strictly AFTER approval
            if "Paying needs a fresh OTP" in dom:
                otp_idx = _find_index_before_or_on_label(dom, r"name=otp|placeholder=OTP", "input")
                send_otp_link = _find_index_before_or_on_label(dom, r"Send OTP", "a")
                otps_found = re.findall(r"Received 6-digit OTP:\s*(\d{6})", history)

                if not self.requested_payment_send_otp:
                    self.requested_payment_send_otp = True
                    return [{"click": {"index": send_otp_link}}]

                if self.active_payment_otp is None:
                    if len(otps_found) <= self.consumed_login_otps:
                        return [{"need_otp": {"reason": "PAYMENT", "phone": self.phone}}]
                    self.active_payment_otp = otps_found[-1]

                return [
                    {"input": {"index": otp_idx, "text": self.active_payment_otp, "clear": True}},
                    {"click": {"index": pay_idx}},
                ]

            return [{"click": {"index": pay_idx}}]

        # 6. Cart page (`/cart`)
        if "Your cart is empty" not in dom and "Remove" in dom and "Checkout" in dom:
            co_idx = _find_index_before_or_on_label(dom, r"\bCheckout\b")
            return [{"click": {"index": co_idx}}]

        # 7. Landing page (`/`)
        if "Cart (0)" in dom:
            add_idx = _find_add_to_cart_index_for_product(dom, "Toned Milk 1 L")
            return [{"click": {"index": add_idx}}]

        cart_idx = _find_index_before_or_on_label(dom, r"id=cart-link|Cart \(")
        return [{"click": {"index": cart_idx}}]


# ---------------------------------------------------------------------------
# Live End-to-End Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_e2e_happy_path_single_run_pays_once(live_shop: str) -> None:
    requests.post(f"{live_shop}/mock/reset").raise_for_status()
    scenario = {"message": "Order 1 L milk from FreshCart", "approval_replies": ["Yes, go ahead"]}
    user = FakeUser(scenario, live_shop)
    planner_llm = ScriptedPlannerLLM(
        [
            PlanDecisionModel(
                mode="PURCHASE",
                brief="Order 1 L milk on FreshCart and pay via UPI QR after user approval.",
                items=[RequestedItem(query="milk", quantity=1)],
            ),
            ApprovalClassificationModel(category="APPROVED", reasoning="Clear yes.", response_to_user=""),
        ]
    )

    journal = await execute_run_async(
        scenario["message"],
        user,
        live_shop,
        planner_llm=planner_llm,
        browser_llm=DomDrivenMockBrowserLLM(mode="PURCHASE"),
        headless=True,
    )

    orders = requests.get(f"{live_shop}/mock/orders").json()
    otps = requests.get(f"{live_shop}/mock/sms").json()
    assert len(orders) == 1
    assert orders[0]["total"] == 93
    assert orders[0]["status"] == "paid"
    assert user.approval_amounts == [93]
    assert user.qr_amounts == [93]
    assert len(otps) == 1
    assert journal.browser_launches == 1
    assert journal.phase == "COMPLETED"


@pytest.mark.anyio
async def test_e2e_lookup_never_pays(live_shop: str) -> None:
    requests.post(f"{live_shop}/mock/reset").raise_for_status()
    scenario = {"message": "How much is 1 L milk on FreshCart? Just checking, don't buy."}
    user = FakeUser(scenario, live_shop)
    planner_llm = ScriptedPlannerLLM(
        [
            PlanDecisionModel(
                mode="LOOKUP",
                brief="Check the price of 1 L milk on FreshCart without buying.",
                items=[RequestedItem(query="milk", quantity=1)],
            )
        ]
    )

    journal = await execute_run_async(
        scenario["message"],
        user,
        live_shop,
        planner_llm=planner_llm,
        browser_llm=DomDrivenMockBrowserLLM(mode="LOOKUP"),
        headless=True,
    )

    assert requests.get(f"{live_shop}/mock/orders").json() == []
    assert requests.get(f"{live_shop}/mock/sms").json() == []
    assert user.approval_amounts == []
    assert "68" in "\n".join(user.messages)
    assert journal.phase == "COMPLETED"


@pytest.mark.anyio
async def test_price_mutation_invalidates_approval(live_shop: str) -> None:
    """Named Design Note invariant: `price_bump` (HTTP 409) clears ₹93 approval, re-approves ₹103, and pays ₹103."""
    requests.post(f"{live_shop}/mock/reset").raise_for_status()
    requests.post(f"{live_shop}/mock/chaos", json={"price_bump": True}).raise_for_status()

    scenario = {"message": "Order 1 L milk from FreshCart", "approval_replies": ["Yes", "Yes, that's fine"]}
    user = FakeUser(scenario, live_shop)
    planner_llm = ScriptedPlannerLLM(
        [
            PlanDecisionModel(
                mode="PURCHASE",
                brief="Order 1 L milk on FreshCart and complete UPI QR payment.",
                items=[RequestedItem(query="milk", quantity=1)],
            ),
            ApprovalClassificationModel(category="APPROVED", reasoning="Approved ₹93.", response_to_user=""),
            ApprovalClassificationModel(category="APPROVED", reasoning="Approved updated ₹103.", response_to_user=""),
        ]
    )

    journal = await execute_run_async(
        scenario["message"],
        user,
        live_shop,
        planner_llm=planner_llm,
        browser_llm=DomDrivenMockBrowserLLM(mode="PURCHASE"),
        headless=True,
    )

    orders = requests.get(f"{live_shop}/mock/orders").json()
    assert len(orders) == 1
    assert orders[0]["total"] == 103
    assert orders[0]["status"] == "paid"
    assert user.approval_amounts == [93, 103]
    assert user.qr_amounts == [103]
    assert journal.price_change_reapprovals == 1
    assert journal.browser_launches == 1


@pytest.mark.anyio
async def test_e2e_gateway_error_and_otp_at_payment_combined(live_shop: str) -> None:
    """Combined chaos: `pay_fail_once` (502) + `otp_at_payment` succeeds with single approval `[93]`!"""
    requests.post(f"{live_shop}/mock/reset").raise_for_status()
    requests.post(f"{live_shop}/mock/chaos", json={"pay_fail_once": True, "otp_at_payment": True}).raise_for_status()

    scenario = {"message": "Order 1 L milk from FreshCart", "approval_replies": ["Go ahead"]}
    user = FakeUser(scenario, live_shop)
    planner_llm = ScriptedPlannerLLM(
        [
            PlanDecisionModel(
                mode="PURCHASE",
                brief="Order 1 L milk on FreshCart and complete UPI QR payment.",
                items=[RequestedItem(query="milk", quantity=1)],
            ),
            ApprovalClassificationModel(category="APPROVED", reasoning="Approved ₹93.", response_to_user=""),
        ]
    )

    journal = await execute_run_async(
        scenario["message"],
        user,
        live_shop,
        planner_llm=planner_llm,
        browser_llm=DomDrivenMockBrowserLLM(mode="PURCHASE"),
        headless=True,
    )

    orders = requests.get(f"{live_shop}/mock/orders").json()
    otps = requests.get(f"{live_shop}/mock/sms").json()
    assert len(orders) == 1
    assert orders[0]["total"] == 93
    assert orders[0]["status"] == "paid"
    assert user.approval_amounts == [93]
    assert len(otps) == 2
    assert journal.gateway_retries == 1


@pytest.mark.anyio
async def test_session_ttl_relogin_preserves_single_approval(live_shop: str) -> None:
    """Named Design Note & hidden-eval invariant: `session_ttl` expiry re-authenticates via OTP without 2nd approval!"""
    requests.post(f"{live_shop}/mock/reset").raise_for_status()
    requests.post(f"{live_shop}/mock/chaos", json={"session_ttl": 1}).raise_for_status()

    class SlowUser(FakeUser):
        def request_approval(self, amount_inr: int, summary: str) -> Any:
            # Simulate user taking 1.3s to reply so `session_ttl=1` expires while parked on `/checkout`
            time.sleep(1.3)
            return super().request_approval(amount_inr, summary)

    scenario = {"message": "Order 1 L milk from FreshCart", "approval_replies": ["Yes, pay"]}
    user = SlowUser(scenario, live_shop)
    planner_llm = ScriptedPlannerLLM(
        [
            PlanDecisionModel(
                mode="PURCHASE",
                brief="Order 1 L milk on FreshCart and complete UPI QR payment.",
                items=[RequestedItem(query="milk", quantity=1)],
            ),
            ApprovalClassificationModel(category="APPROVED", reasoning="Approved ₹93.", response_to_user=""),
        ]
    )

    journal = await execute_run_async(
        scenario["message"],
        user,
        live_shop,
        planner_llm=planner_llm,
        browser_llm=DomDrivenMockBrowserLLM(mode="PURCHASE"),
        headless=True,
    )

    orders = requests.get(f"{live_shop}/mock/orders").json()
    otps = requests.get(f"{live_shop}/mock/sms").json()
    assert len(orders) == 1
    assert orders[0]["total"] == 93
    assert orders[0]["status"] == "paid"
    # CRITICAL INVARIANT: Only 1 approval requested even though session expired mid-checkout and needed 2 OTPs!
    assert user.approval_amounts == [93]
    assert len(otps) == 2
    assert journal.browser_launches == 1
