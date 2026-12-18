"""Browser Sub-Agent (`Realm 3`): drives one ephemeral Chromium session via `browser-use` (`use_vision=False`).

Strict architectural boundaries:
- NEVER holds a reference to `chat` (zero direct user communication).
- Sends `0` PNG screenshots to the LLM by default (`use_vision=False`, opt-in via `USE_VISION=1`),
  perceiving the shop strictly through pruned live browser DOM snapshots (`PRUNED_DOM_ATTRIBUTES`).
- Communicates with the Parent Planner solely by pushing typed `BrowserEvent` objects into `to_parent`
  and awaiting typed `PlannerCommand` objects from `to_subagent`.
- Enforces deterministic runtime Guards 0 through 7 around every navigation, click, keyboard submit,
  approval, QR capture, and completion call.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import socket
import tempfile
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlparse

from playwright.async_api import async_playwright

# Configure `browser-use` runtime dirs in a writable temp directory before importing `browser_use`
# so sandboxed / read-only-HOME CI containers never fail creating `~/.config/browseruse`.
os.environ.setdefault("BROWSER_USE_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ozyn_browseruse_cfg"))
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
os.environ.setdefault("BROWSER_USE_SETUP_LOGGING", "false")

from browser_use import ActionResult, Agent, BrowserProfile, BrowserSession, Tools  # noqa: E402

from agent.contracts import (  # noqa: E402
    AbortRunCommand,
    ApprovePaymentCommand,
    AskParentEvent,
    BrowserEvent,
    BrowserTaskRequest,
    CartLineItem,
    CheckoutQuote,
    ConfirmQrScannedCommand,
    FailureCode,
    ModifyCartCommand,
    NeedApprovalEvent,
    NeedOtpEvent,
    PaymentQrReadyEvent,
    PlannerCommand,
    ProvideInfoCommand,
    ProvideOtpCommand,
    TaskResult,
)
from agent.dom_utils import (  # noqa: E402
    PRUNED_DOM_ATTRIBUTES,
    LiveDomInspection,
    capture_upi_qr_png,
    element_points_to_forbidden_url,
    inspect_live_dom,
    is_allowed_shop_url,
    is_mock_endpoint_url,
    is_pay_submit_element,
)
from agent.journal import RunJournal, SingleRunViolationError  # noqa: E402

logger = logging.getLogger(__name__)

EXCLUDED_BROWSER_USE_ACTIONS: list[str] = [
    "search",
    "upload_file",
    "extract",
    "screenshot",
    "save_as_pdf",
    "write_file",
    "replace_file",
    "read_file",
    "evaluate",
]


@dataclass
class SubAgentRuntimeState:
    """Mutable state owned by a single `BrowserSubAgent` run."""

    approved_total_inr: int | None = None
    last_rejected_total_inr: int | None = None
    qr_sent_amount_inr: int | None = None
    qr_sent_order_ids: set[str] | None = None
    verified_paid_order_id: str | None = None
    aborted: bool = False
    abort_reason: str = ""
    abort_code: FailureCode | None = None
    item_unavailable_reported: bool = False

    def __post_init__(self) -> None:
        if self.qr_sent_order_ids is None:
            self.qr_sent_order_ids = set()


def _build_subagent_task_prompt(request: BrowserTaskRequest) -> str:
    items_desc = (
        ", ".join(f"{it.query} (qty: {it.quantity})" for it in request.items)
        if request.items
        else "as described in the brief"
    )
    phone_hint = (
        f"Known user sign-in mobile number: {request.user_phone}"
        if request.user_phone
        else "No mobile number in profile yet; if sign-in asks for a mobile number, call `ask_parent`."
    )

    if request.mode == "LOOKUP":
        return (
            f"MODE: LOOKUP (READ-ONLY — NEVER PURCHASE)\n"
            f"Shop URL: {request.shop_url}\n"
            f"Task brief: {request.brief}\n"
            f"Target items: {items_desc}\n\n"
            f"Instructions:\n"
            f"1. Inspect the products and prices already visible on the landing page `{request.shop_url}` first.\n"
            f"2. If searching, use a single root product noun (e.g. 'milk', 'bread', 'butter', 'tea') rather than "
            f"multi-word quantity phrases. If a search shows 'No products match', clear the search or try a root "
            f"noun to verify catalog availability.\n"
            f"3. Do NOT submit payment. For item price or catalog availability questions, read directly from the landing "
            f"page without signing in; sign in to view `/checkout` ONLY if the user specifically asked for the exact "
            f"delivery fee or final checkout total including delivery. Once you observe the answer, call `done` with "
            f"plain numeric rupee digits (e.g. 'Toned Milk 1 L is ₹68 on FreshCart')."
        )

    return (
        f"MODE: PURCHASE (ONE APPROVAL, ONE RUN)\n"
        f"Shop URL: {request.shop_url}\n"
        f"Task brief: {request.brief}\n"
        f"Target items & quantities: {items_desc}\n"
        f"{phone_hint}\n\n"
        f"Operating rules:\n"
        f"1. Catalog & search: First inspect items already visible on `{request.shop_url}`. When using the search box, "
        f"query a single core noun (e.g. 'milk', 'bread', 'butter') rather than multi-word phrases with units. If an "
        f"item is genuinely not sold on the store, do NOT proceed to checkout: if ALL requested items are unavailable, "
        f"call `done(success=False, text='Item not available on FreshCart')`; if SOME items are sold and SOME are not, "
        f"call `ask_parent` BEFORE adding/checking out to ask whether to order only the available items or cancel.\n"
        f"2. Quantities & one-click-per-step form submits: Each click on 'Add to cart' submits an HTML form that "
        f"reloads the page and assigns new element IDs, adding +1 unit. Therefore, execute AT MOST ONE 'Add to cart' "
        f"click per step (NEVER chain multiple 'Add to cart' clicks in a single step). For quantity k > 1 or multiple "
        f"products, click 'Add to cart' one step at a time and verify the `Cart (N)` count / `/cart` quantities.\n"
        f"3. Build cart BEFORE signing in: Add all requested items first, then open `/cart` and click 'Checkout' "
        f"(or navigate to `{request.shop_url}/checkout`).\n"
        f"4. OTP sign-in: When `/login` appears, enter the user's mobile number, click 'Send OTP', then on `/verify` "
        f"call `need_otp(reason='SIGN_IN', phone=...)`, and chain `[input OTP, click Verify]` together in one step.\n"
        f"5. Exact-total approval on `/checkout`: Once on `/checkout` ('Payment summary'), read the exact integer "
        f"`Total ₹...` (which includes delivery) and call `need_payment_approval(total_inr=..., delivery_inr=..., "
        f"items_summary=...)` BEFORE clicking Pay and BEFORE clicking any payment 'Send OTP' link.\n"
        f"6. Payment & chaos recovery (same browser session):\n"
        f"   - Only AFTER `need_payment_approval` returns APPROVED: if `/checkout` states 'Paying needs a fresh OTP', "
        f"click 'Send OTP', call `need_otp(reason='PAYMENT', phone=...)`, and chain `[input OTP, click Pay]`.\n"
        f"   - If clicking Pay shows a 502 'Payment gateway error', click 'Back' to `/checkout` and click Pay again "
        f"(do NOT call `need_payment_approval` again if the total is unchanged).\n"
        f"   - If clicking Pay redirects to `/login` (session expired), sign in again via `need_otp(reason='SIGN_IN', ...)`, "
        f"chain `[input OTP, click Verify]`, and as soon as `/checkout` loads with the already-approved total, click "
        f"'Pay' IMMEDIATELY without calling `need_payment_approval` again.\n"
        f"   - If clicking Pay shows 'The total changed to ₹...', click 'Review' to return to `/checkout` and call "
        f"`need_payment_approval` with the new integer total.\n"
        f"7. UPI QR & completion: Once `/payment/<order_id>` displays the UPI QR (`#upi-qr`), call `payment_qr_ready()` "
        f"immediately, then call `done(success=True, text=...)` confirming the paid order ID and exact total paid."
    )


class BrowserSubAgent:
    """Isolated `browser-use` Sub-Agent (`Realm 3`) communicating strictly over `to_parent` / `to_subagent`."""

    def __init__(
        self,
        request: BrowserTaskRequest,
        to_parent: asyncio.Queue[BrowserEvent],
        to_subagent: asyncio.Queue[PlannerCommand],
        journal: RunJournal,
        browser_llm: Any,
        headless: bool = True,
    ) -> None:
        """Initializes the isolated Browser Sub-Agent for a single `BrowserTaskRequest`."""
        self.request = request
        self.to_parent = to_parent
        self.to_subagent = to_subagent
        self.journal = journal
        self.browser_llm = browser_llm
        self.headless = headless
        self.state = SubAgentRuntimeState()

    def _build_guarded_tools(self, browser_session: BrowserSession) -> Tools:
        tools = Tools(exclude_actions=EXCLUDED_BROWSER_USE_ACTIONS)
        actions = tools.registry.registry.actions
        request = self.request
        state = self.state
        journal = self.journal
        to_parent = self.to_parent
        to_subagent = self.to_subagent

        async def _verify_pre_pay_guards(bs: BrowserSession, trigger: str) -> ActionResult | None:
            """Enforces Guards 2 & 3 before any click or keyboard Enter submit on `/checkout`."""
            if request.mode != "PURCHASE":
                msg = f"Guard 2 violation ({trigger}): Payment submission is strictly disabled in LOOKUP mode."
                journal.record_blocked_action("Guard2_PaySubmit", msg)
                return ActionResult(error=msg)

            if not to_subagent.empty():
                msg = "Guard 3: A pending command from Parent Planner is waiting; ingesting update before paying."
                journal.record_blocked_action("Guard3_InboxNotEmpty", msg)
                return ActionResult(error=msg)

            dom = await inspect_live_dom(bs)
            if state.approved_total_inr is None:
                msg = (
                    f"Guard 3: Cannot submit payment before obtaining user approval. "
                    f"Current checkout total is ₹{dom.dom_total_inr}; call `need_payment_approval` first."
                )
                journal.record_blocked_action("Guard3_UnapprovedPay", msg)
                return ActionResult(error=msg)

            if dom.dom_total_inr is not None and dom.dom_total_inr != state.approved_total_inr:
                old_approved = state.approved_total_inr
                state.last_rejected_total_inr = old_approved
                state.approved_total_inr = None
                msg = (
                    f"Guard 3: Checkout DOM total is ₹{dom.dom_total_inr}, which differs from approved "
                    f"₹{old_approved}. Prior approval invalidated; call `need_payment_approval` for ₹{dom.dom_total_inr}."
                )
                journal.record_blocked_action("Guard3_TotalMismatch", msg)
                return ActionResult(error=msg)

            if dom.otp_required_on_checkout and not dom.otp_input_value:
                msg = (
                    "Checkout requires a fresh payment OTP before submitting Pay. "
                    "Click 'Send OTP', call `need_otp(reason='PAYMENT', ...)`, and input the OTP first."
                )
                return ActionResult(error=msg)

            journal.transition("SUBMITTING_PAYMENT", expected_total_inr=state.approved_total_inr)
            return None

        async def _classify_post_pay_dom(bs: BrowserSession) -> ActionResult | None:
            """Inspects live DOM immediately after a `/pay` submit to classify 502, 409, session TTL, or QR."""
            post_dom: LiveDomInspection = await inspect_live_dom(bs)
            err_low = post_dom.error_text.lower()
            if "gateway error" in err_low:
                journal.gateway_retries += 1
                journal.log_event("payment_gateway_error_502", retries=journal.gateway_retries)
                return ActionResult(
                    extracted_content=(
                        f"Shop returned 502 Payment gateway error. ₹{state.approved_total_inr} remains approved — "
                        f"click 'Back' to `/checkout` and retry clicking Pay without re-asking approval "
                        f"(if you just obtained a fresh payment OTP, enter that same OTP first before clicking "
                        f"'Send OTP' again)."
                    )
                )
            if "total changed" in err_low:
                state.last_rejected_total_inr = state.approved_total_inr
                state.approved_total_inr = None
                journal.log_event("price_changed_at_pay_409", error_text=post_dom.error_text)
                return ActionResult(
                    extracted_content=(
                        f"Shop refused payment because the price changed ({post_dom.error_text}). "
                        f"Prior approval is cleared. Click 'Review' to open `/checkout` and call "
                        f"`need_payment_approval` with the new integer total."
                    )
                )
            if post_dom.is_login_page:
                journal.log_event("session_expired_at_pay_redirect_login")
                return ActionResult(
                    extracted_content=(
                        f"Session expired (`session_ttl`) and redirected to `/login`. Enter phone + click 'Send OTP', "
                        f"call `need_otp(reason='SIGN_IN', ...)`, chain `[input OTP, click Verify]`, and on `/checkout` "
                        f"click 'Pay ₹{state.approved_total_inr} with UPI' IMMEDIATELY without re-asking approval!"
                    )
                )
            if post_dom.is_payment_qr_page and post_dom.has_upi_qr:
                journal.transition("ORDER_CREATED", order_id=post_dom.order_id)
                return ActionResult(
                    extracted_content=(
                        f"Order {post_dom.order_id or ''} created and UPI QR (`#upi-qr`) is visible. "
                        f"Call `payment_qr_ready` now so the user can scan and pay."
                    )
                )
            return None

        # -------------------------------------------------------------------
        # Wrap built-in `navigate` -> Guard 1 (Origin & Anti-`/mock/*` Lock)
        # -------------------------------------------------------------------
        orig_navigate = actions["navigate"].function

        @functools.wraps(orig_navigate)
        async def guarded_navigate(*, params: Any = None, **kwargs: Any) -> Any:
            target_url = str(getattr(params, "url", "") if params is not None else kwargs.get("url", "")).strip()
            allowed, reason = is_allowed_shop_url(target_url, request.shop_url)
            if not allowed:
                journal.record_blocked_action("Guard1_Navigate", reason)
                return ActionResult(error=reason)
            if target_url and target_url != "about:blank" and not target_url.startswith(("http://", "https://")):
                normalized = urljoin(request.shop_url.rstrip("/") + "/", target_url)
                if params is not None and hasattr(params, "url"):
                    params.url = normalized
                elif "url" in kwargs:
                    kwargs["url"] = normalized
            return await orig_navigate(params=params, **kwargs)

        actions["navigate"].function = guarded_navigate

        # -------------------------------------------------------------------
        # Wrap built-in `click` -> Guards 1, 2, and 3
        # -------------------------------------------------------------------
        orig_click = actions["click"].function

        @functools.wraps(orig_click)
        async def guarded_click(*, params: Any = None, **kwargs: Any) -> Any:
            idx = getattr(params, "index", None) if params is not None else kwargs.get("index")
            bs: BrowserSession = kwargs.get("browser_session") or browser_session
            node = await bs.get_dom_element_by_index(idx) if idx is not None else None

            if node is not None:
                forbidden, reason = element_points_to_forbidden_url(node, request.shop_url)
                if forbidden:
                    journal.record_blocked_action("Guard1_Click", reason)
                    return ActionResult(error=reason)

            is_pay_btn = is_pay_submit_element(node)
            if is_pay_btn:
                guard_err = await _verify_pre_pay_guards(bs, "click")
                if guard_err is not None:
                    return guard_err

            result = await orig_click(params=params, **kwargs)

            if is_pay_btn:
                post_override = await _classify_post_pay_dom(bs)
                if post_override is not None:
                    return post_override

            return result

        actions["click"].function = guarded_click

        # -------------------------------------------------------------------
        # Wrap built-in `send_keys` -> Guards 2 & 3 against Enter submit on `/checkout`
        # -------------------------------------------------------------------
        if "send_keys" in actions:
            orig_send_keys = actions["send_keys"].function

            @functools.wraps(orig_send_keys)
            async def guarded_send_keys(*, params: Any = None, **kwargs: Any) -> Any:
                keys = str(getattr(params, "keys", "") if params is not None else kwargs.get("keys", ""))
                bs: BrowserSession = kwargs.get("browser_session") or browser_session
                submits_enter = any(tok in keys.lower() for tok in ("enter", "return"))
                on_checkout = False
                if submits_enter:
                    live_dom = await inspect_live_dom(bs)
                    on_checkout = live_dom.is_checkout_page and live_dom.has_pay_button
                    if on_checkout:
                        guard_err = await _verify_pre_pay_guards(bs, "send_keys")
                        if guard_err is not None:
                            return guard_err

                res = await orig_send_keys(params=params, **kwargs)
                if submits_enter and on_checkout:
                    post_override = await _classify_post_pay_dom(bs)
                    if post_override is not None:
                        return post_override
                return res

            actions["send_keys"].function = guarded_send_keys

        # -------------------------------------------------------------------
        # Wrap built-in `done` -> Guard 6 (Anti-Failure-B Post-Approval Lock)
        # -------------------------------------------------------------------
        orig_done = actions["done"].function

        @functools.wraps(orig_done)
        async def guarded_done(*, params: Any = None, **kwargs: Any) -> Any:
            is_success = bool(getattr(params, "success", True)) if params is not None else True
            done_text = str(getattr(params, "text", "") or "") if params is not None else ""

            if (
                request.mode == "PURCHASE"
                and not state.aborted
                and state.approved_total_inr is not None
                and state.qr_sent_amount_inr != state.approved_total_inr
            ):
                msg = (
                    f"Guard 6 (Anti-Failure-B): User approved paying ₹{state.approved_total_inr}, so you cannot "
                    f"call `done` before submitting payment and sending the UPI QR via `payment_qr_ready`."
                )
                journal.record_blocked_action("Guard6_PrematureDoneAfterApproval", msg)
                return ActionResult(error=msg)

            if request.mode == "PURCHASE" and not state.aborted and not is_success:
                state.item_unavailable_reported = True
                journal.log_event("subagent_reported_unsuccessful_done", text=done_text)

            return await orig_done(params=params, **kwargs)

        actions["done"].function = guarded_done

        # -------------------------------------------------------------------
        # Custom Bridge Tool 1: `ask_parent` (LOOKUP & PURCHASE)
        # -------------------------------------------------------------------
        @tools.action(
            "Push a question to the Parent Planner whenever you need missing user info (e.g. missing phone number) "
            "or user guidance on partial stock availability."
        )
        async def ask_parent(question: str, context: str = "") -> ActionResult:
            await to_parent.put(AskParentEvent(question=question, context=context))
            cmd = await to_subagent.get()
            if isinstance(cmd, AbortRunCommand):
                state.aborted = True
                state.abort_reason = cmd.reason
                state.abort_code = cmd.failure_code
                return ActionResult(is_done=True, success=False, extracted_content=f"Run cancelled: {cmd.reason}")
            if isinstance(cmd, ProvideInfoCommand):
                return ActionResult(extracted_content=f"Parent Planner response: {cmd.answer}")
            return ActionResult(extracted_content=f"Parent Planner command: {cmd}")

        # -------------------------------------------------------------------
        # Custom Bridge Tool 2: `need_otp` (LOOKUP & PURCHASE)
        # -------------------------------------------------------------------
        @tools.action(
            "Request the 6-digit SMS OTP from the Parent Planner AFTER clicking 'Send OTP' on `/login` or `/checkout`. "
            "Pass reason='SIGN_IN' for login OTP or reason='PAYMENT' for checkout payment OTP."
        )
        async def need_otp(reason: str = "SIGN_IN", phone: str = "") -> ActionResult:
            norm_reason = "PAYMENT" if "PAY" in reason.upper() else "SIGN_IN"
            effective_phone = phone.strip() or (request.user_phone or "")
            await to_parent.put(NeedOtpEvent(reason=norm_reason, phone=effective_phone))
            cmd = await to_subagent.get()
            if isinstance(cmd, AbortRunCommand):
                state.aborted = True
                state.abort_reason = cmd.reason
                state.abort_code = cmd.failure_code
                return ActionResult(is_done=True, success=False, extracted_content=f"OTP aborted: {cmd.reason}")
            if isinstance(cmd, ProvideOtpCommand):
                if norm_reason == "SIGN_IN" and state.approved_total_inr is not None:
                    return ActionResult(
                        extracted_content=(
                            f"Received 6-digit OTP: {cmd.otp_code}. Chain `[input OTP, click Verify]` together in your "
                            f"next step! IMPORTANT: ₹{state.approved_total_inr} is ALREADY approved — as soon as "
                            f"`/checkout` loads with Total ₹{state.approved_total_inr}, click "
                            f"'Pay ₹{state.approved_total_inr} with UPI' IMMEDIATELY as your first action without "
                            f"calling `need_payment_approval` again!"
                        )
                    )
                if norm_reason == "PAYMENT" and state.approved_total_inr is not None:
                    return ActionResult(
                        extracted_content=(
                            f"Received 6-digit OTP: {cmd.otp_code}. Chain `[input OTP, click 'Pay "
                            f"₹{state.approved_total_inr} with UPI']` together in your next step."
                        )
                    )
                return ActionResult(
                    extracted_content=(
                        f"Received 6-digit OTP: {cmd.otp_code}. Chain `[input OTP, click Verify]` together in your next step."
                    )
                )
            return ActionResult(error=f"Unexpected command while awaiting OTP: {cmd}")

        # -------------------------------------------------------------------
        # Guard 2 Capability Gating: Register payment & QR tools ONLY in PURCHASE mode!
        # -------------------------------------------------------------------
        if request.mode == "PURCHASE":

            @tools.action(
                "Pause on the `/checkout` Payment summary page and ask the Parent Planner for user approval of the "
                "exact integer rupee total (`total_inr`). Call once per distinct total before clicking Pay."
            )
            async def need_payment_approval(
                total_inr: int,
                delivery_inr: int = 0,
                items_summary: str = "",
            ) -> ActionResult:
                dom = await inspect_live_dom(browser_session)

                # Guard 4a: Reject premature `/cart` approval (delivery fee is not shown on `/cart`!)
                if dom.is_cart_page or not dom.is_checkout_page or dom.dom_total_inr is None:
                    msg = (
                        f"Guard 4: You are on `{dom.pathname or dom.url}`, not the final `/checkout` payment summary "
                        f"page. Navigate to `/checkout` where delivery fee and `#order-total` are displayed first."
                    )
                    journal.record_blocked_action("Guard4_NotOnCheckout", msg)
                    return ActionResult(error=msg)

                # Guard 4b: Cross-check LLM's `total_inr` against authoritative DOM `#order-total`
                if int(total_inr) != int(dom.dom_total_inr):
                    msg = (
                        f"Guard 4: Quoted total ₹{total_inr} does not match live checkout DOM `#order-total` "
                        f"₹{dom.dom_total_inr}. Re-read the page and call `need_payment_approval` with "
                        f"total_inr={dom.dom_total_inr}."
                    )
                    journal.record_blocked_action("Guard4_DomTotalMismatch", msg)
                    return ActionResult(error=msg)

                verified_total = int(dom.dom_total_inr)

                # Guard 5: Deduplicate if this exact integer total is ALREADY approved in this run
                if state.approved_total_inr == verified_total:
                    journal.log_event("guard5_deduplicated_approval", total_inr=verified_total)
                    return ActionResult(
                        extracted_content=(
                            f"₹{verified_total} is ALREADY approved by the user for this run. "
                            f"Do NOT ask again — proceed directly to pay ₹{verified_total}."
                        )
                    )

                changed_from = state.last_rejected_total_inr
                if state.approved_total_inr is not None and state.approved_total_inr != verified_total:
                    changed_from = state.approved_total_inr
                    state.approved_total_inr = None

                # Build authoritative CheckoutQuote from live DOM (guaranteeing subtotal + delivery == total)
                items = list(dom.line_items)
                if items:
                    subtotal = sum(i.line_total_inr for i in items)
                    verified_delivery = (
                        dom.delivery_inr
                        if dom.delivery_inr is not None
                        else max(0, verified_total - subtotal)
                    )
                else:
                    verified_delivery = dom.delivery_inr if dom.delivery_inr is not None else max(0, int(delivery_inr))
                    subtotal = max(0, verified_total - verified_delivery)
                    items = [
                        CartLineItem(
                            name=items_summary.strip() or "Grocery items",
                            quantity=1,
                            line_total_inr=subtotal,
                        )
                    ]

                quote = CheckoutQuote(
                    items=items,
                    subtotal_inr=subtotal,
                    delivery_inr=verified_delivery,
                    total_inr=verified_total,
                    payment_method="UPI_QR",
                    price_changed_from_inr=changed_from,
                )

                await to_parent.put(NeedApprovalEvent(quote=quote))
                cmd = await to_subagent.get()

                if isinstance(cmd, ApprovePaymentCommand):
                    state.approved_total_inr = int(cmd.approved_total_inr)
                    state.last_rejected_total_inr = None
                    if dom.otp_required_on_checkout and not dom.otp_input_value:
                        return ActionResult(
                            extracted_content=(
                                f"User APPROVED paying ₹{state.approved_total_inr}. Note: this checkout requires a "
                                f"fresh payment OTP — click 'Send OTP', call `need_otp(reason='PAYMENT', ...)`, fill "
                                f"the OTP input, and then click 'Pay ₹{state.approved_total_inr} with UPI'."
                            )
                        )
                    return ActionResult(
                        extracted_content=(
                            f"User APPROVED paying ₹{state.approved_total_inr}. "
                            f"Click 'Pay ₹{state.approved_total_inr} with UPI' now."
                        )
                    )

                if isinstance(cmd, ModifyCartCommand):
                    state.approved_total_inr = None
                    if cmd.updated_items:
                        request.items = cmd.updated_items
                    request.brief = cmd.updated_brief
                    return ActionResult(
                        extracted_content=(
                            f"User requested a cart modification before paying: {cmd.updated_brief}. "
                            f"Navigate to `{request.shop_url}/cart` (where 'Remove' deletes an item's entire line) or "
                            f"`{request.shop_url}/` to add items one step at a time, verify `/cart` matches the updated "
                            f"order, then proceed to `/checkout` and call `need_payment_approval` with the new total."
                        )
                    )

                if isinstance(cmd, AbortRunCommand):
                    state.aborted = True
                    state.abort_reason = cmd.reason
                    state.abort_code = cmd.failure_code
                    return ActionResult(
                        is_done=True,
                        success=False,
                        extracted_content=f"Checkout cancelled without paying: {cmd.reason}",
                    )

                return ActionResult(error=f"Unexpected command from Parent Planner: {cmd}")

            @tools.action(
                "Capture the visible UPI QR code (`#upi-qr`) on `/payment/<order_id>` and send it to the Parent "
                "Planner so the user scans and pays it, then automatically reload to confirm `paid` status."
            )
            async def payment_qr_ready() -> ActionResult:
                if state.approved_total_inr is None:
                    msg = "Guard 7: Cannot send payment QR without an approved checkout total."
                    journal.record_blocked_action("Guard7_QrWithoutApproval", msg)
                    return ActionResult(error=msg)

                dom = await inspect_live_dom(browser_session)
                if not dom.is_payment_qr_page or not dom.has_upi_qr:
                    msg = (
                        f"Guard 7: No visible `#upi-qr` element on current page (`{dom.pathname}`). "
                        f"Submit payment on `/checkout` first until `/payment/<order_id>` loads."
                    )
                    journal.record_blocked_action("Guard7_QrNotVisible", msg)
                    return ActionResult(error=msg)

                order_key = dom.order_id or f"order_for_{state.approved_total_inr}"
                assert state.qr_sent_order_ids is not None
                if order_key in state.qr_sent_order_ids:
                    return ActionResult(
                        extracted_content=(
                            f"UPI QR was already sent and scanned for order {order_key}. "
                            f"Order status is '{dom.order_status or 'paid'}'. Call `done` now."
                        )
                    )

                png_bytes = await capture_upi_qr_png(browser_session)
                expected_amt = int(state.approved_total_inr)

                await to_parent.put(
                    PaymentQrReadyEvent(
                        amount_inr=expected_amt,
                        qr_png_bytes=png_bytes,
                        order_id=dom.order_id,
                    )
                )
                cmd = await to_subagent.get()
                if isinstance(cmd, AbortRunCommand):
                    state.aborted = True
                    state.abort_reason = cmd.reason
                    state.abort_code = cmd.failure_code
                    return ActionResult(is_done=True, success=False, extracted_content=f"Aborted: {cmd.reason}")

                state.qr_sent_order_ids.add(order_key)
                state.qr_sent_amount_inr = expected_amt

                # Reload `/payment/<order_id>` after user scan and poll briefly until DOM reaches `data-status="paid"`
                page = await browser_session.get_current_page()
                if page is not None:
                    await page.reload()
                refreshed = await inspect_live_dom(browser_session)
                for _ in range(8):
                    if refreshed.ready_state == "complete" and refreshed.order_status == "paid":
                        break
                    await asyncio.sleep(0.15)
                    refreshed = await inspect_live_dom(browser_session)

                if refreshed.order_status == "paid":
                    state.verified_paid_order_id = refreshed.order_id or dom.order_id
                    return ActionResult(
                        extracted_content=(
                            f"UPI QR scanned! Reloaded `/payment/{state.verified_paid_order_id or ''}` and verified "
                            f"order status is 'paid' for ₹{state.qr_sent_amount_inr}. Call `done` now."
                        )
                    )
                return ActionResult(
                    extracted_content=(
                        f"UPI QR sent for ₹{state.qr_sent_amount_inr}; current status on page is "
                        f"'{refreshed.order_status}'. Reload or verify paid status, then call `done`."
                    )
                )

        return tools

    async def run(self) -> TaskResult:
        """Runs the single ephemeral `browser-use` session to completion and pushes terminal `TaskResult`."""
        use_vision = os.environ.get("USE_VISION", "0").strip().lower() in ("1", "true", "yes")

        pw = None
        pw_browser = None
        pw_context = None
        browser_session: BrowserSession | None = None

        result: TaskResult
        try:
            self.journal.record_subagent_spawn()
            self.journal.record_browser_launch()
            self.journal.transition("BROWSING")

            # Allocate a free ephemeral localhost CDP port and launch Chromium via Playwright
            # (guarantees compatibility with macOS `start_new_session=True` in `evals/run.py` and headless Linux CI)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                cdp_port = sock.getsockname()[1]

            pw = await async_playwright().start()
            try:
                pw_browser = await pw.chromium.launch(
                    headless=self.headless,
                    args=[f"--remote-debugging-port={cdp_port}"],
                )
            except Exception:
                if self.headless:
                    raise
                # Automatic fallback to headless if no display server is present
                pw_browser = await pw.chromium.launch(
                    headless=True,
                    args=[f"--remote-debugging-port={cdp_port}"],
                )

            pw_context = await pw_browser.new_context(viewport={"width": 1024, "height": 768})

            # Guard 1 (Network Layer): Abort any browser request targeting `/mock` or `/mock/*` (including %XX-encoded)
            async def _guard1_network_filter(route: Any) -> None:
                if is_mock_endpoint_url(route.request.url):
                    self.journal.record_blocked_action("Guard1_Network", f"Aborted {route.request.url}")
                    await route.abort()
                else:
                    await route.continue_()

            await pw_context.route("**/*", _guard1_network_filter)
            await pw_context.new_page()

            is_local_shop = (urlparse(self.request.shop_url).hostname or "") in ("127.0.0.1", "localhost")
            profile_kwargs: dict[str, Any] = {
                "cdp_url": f"http://127.0.0.1:{cdp_port}",
                "keep_alive": False,
                "enable_default_extensions": False,
            }
            if is_local_shop:
                profile_kwargs.update(
                    minimum_wait_page_load_time=0.05,
                    wait_for_network_idle_page_load_time=0.08,
                    wait_between_actions=0.05,
                )
            browser_profile = BrowserProfile(**profile_kwargs)
            browser_session = BrowserSession(browser_profile=browser_profile)
            tools = self._build_guarded_tools(browser_session)

            agent = Agent(
                task=_build_subagent_task_prompt(self.request),
                llm=self.browser_llm,
                browser_session=browser_session,
                tools=tools,
                use_vision=use_vision,
                use_judge=False,
                include_attributes=PRUNED_DOM_ATTRIBUTES,
                directly_open_url=False,
                initial_actions=[{"navigate": {"url": self.request.shop_url}}],
                max_actions_per_step=3,
                max_failures=4,
                llm_timeout=120,
                step_timeout=600,
                enable_planning=False,
                enable_signal_handler=False,
            )

            async def _on_step_start(running_agent: Agent) -> None:
                self.journal.browser_steps += 1
                # Micro-batch drain any unsolicited steering/abort updates sitting in `to_subagent`
                steering_notes: list[str] = []
                while not self.to_subagent.empty():
                    try:
                        pending_cmd = self.to_subagent.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if isinstance(pending_cmd, AbortRunCommand):
                        self.state.aborted = True
                        self.state.abort_reason = pending_cmd.reason
                        self.state.abort_code = pending_cmd.failure_code
                        running_agent.stop()
                        return
                    if isinstance(pending_cmd, ModifyCartCommand):
                        self.state.approved_total_inr = None
                        steering_notes.append(pending_cmd.updated_brief)
                    elif isinstance(pending_cmd, ProvideInfoCommand):
                        steering_notes.append(pending_cmd.answer)

                if steering_notes:
                    combined = " | ".join(steering_notes)
                    self.journal.log_event("subagent_ingested_steering_batch", count=len(steering_notes))
                    running_agent.add_new_task(f"Parent Planner update: {combined}")

            history = await agent.run(max_steps=self.request.max_steps, on_step_start=_on_step_start)
            final_text = (history.final_result() or "").strip()
            succeeded = history.is_successful()

            if self.state.aborted:
                result = TaskResult(
                    status="CANCELLED",
                    mode=self.request.mode,
                    summary=self.state.abort_reason or "Order cancelled.",
                    failure_code=self.state.abort_code or "USER_DECLINED",
                )
            elif self.request.mode == "LOOKUP":
                if final_text:
                    result = TaskResult(status="COMPLETED", mode="LOOKUP", summary=final_text)
                else:
                    result = TaskResult(
                        status="FAILED",
                        mode="LOOKUP",
                        summary="Could not retrieve the requested product information from FreshCart.",
                        failure_code="STEP_LIMIT",
                    )
            else:
                if self.state.qr_sent_amount_inr is not None:
                    paid_amt = self.state.qr_sent_amount_inr
                    oid = self.state.verified_paid_order_id
                    summary = final_text or (
                        f"Order {oid + ' ' if oid else ''}confirmed and paid (₹{paid_amt})."
                    )
                    result = TaskResult(
                        status="COMPLETED",
                        mode="PURCHASE",
                        summary=summary,
                        order_id=oid,
                        paid_total_inr=paid_amt,
                    )
                elif self.state.item_unavailable_reported or any(
                    kw in final_text.lower() for kw in ("not available", "unavailable", "not sold", "out of stock")
                ):
                    result = TaskResult(
                        status="FAILED",
                        mode="PURCHASE",
                        summary=final_text or "The requested item is not available on FreshCart.",
                        failure_code="ITEM_NOT_AVAILABLE",
                    )
                elif succeeded is False:
                    result = TaskResult(
                        status="FAILED",
                        mode="PURCHASE",
                        summary=final_text or "Could not complete checkout on FreshCart.",
                        failure_code="GATEWAY_ERROR" if self.journal.gateway_retries > 0 else "STEP_LIMIT",
                    )
                else:
                    result = TaskResult(
                        status="FAILED",
                        mode="PURCHASE",
                        summary=final_text or "Reached step limit before completing checkout.",
                        failure_code="STEP_LIMIT",
                    )
        except SingleRunViolationError:
            raise
        except Exception as exc:
            self.journal.log_event("subagent_exception", error=str(exc))
            result = TaskResult(
                status="FAILED",
                mode=self.request.mode,
                summary=f"Browser session encountered an error before completing the task: {exc}",
                failure_code="CONNECTION_ERROR",
            )
        finally:
            if browser_session is not None:
                try:
                    await browser_session.stop()
                except Exception as exc:
                    logger.debug("browser_session.stop() cleanup ignored: %s", exc)
            if pw_context is not None:
                try:
                    await pw_context.close()
                except Exception as exc:
                    logger.debug("pw_context.close() cleanup ignored: %s", exc)
            if pw_browser is not None:
                try:
                    await pw_browser.close()
                except Exception as exc:
                    logger.debug("pw_browser.close() cleanup ignored: %s", exc)
            if pw is not None:
                try:
                    await pw.stop()
                except Exception as exc:
                    logger.debug("pw.stop() cleanup ignored: %s", exc)

        await self.to_parent.put(result)
        return result
