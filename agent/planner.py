"""Parent Planner Agent (`Realm 2`): owns all `chat.*` user interaction and orchestrates the Sub-Agent.

Strict architectural boundaries:
- NEVER imports `playwright` or `browser_use` (zero browser tools).
- Talks to the User exclusively via `chat.say`, `chat.ask`, `chat.request_otp`,
  `chat.request_approval`, and `chat.send_payment_qr`.
- Talks to the Browser Sub-Agent exclusively through `BrowserTaskRequest` and the
  in-memory lockstep queues (`to_parent` / `to_subagent`) with micro-batch draining.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from agent.contracts import (
    AbortRunCommand,
    ApprovalClassificationModel,
    ApprovePaymentCommand,
    AskParentEvent,
    BrowserEvent,
    BrowserTaskRequest,
    CheckoutQuote,
    ConfirmQrScannedCommand,
    InfoResolutionModel,
    ModifyCartCommand,
    NeedApprovalEvent,
    NeedOtpEvent,
    PaymentQrReadyEvent,
    PlanDecisionModel,
    PlannerCommand,
    ProvideInfoCommand,
    ProvideOtpCommand,
    TaskResult,
)
from agent.journal import RunJournal

T = TypeVar("T", bound=BaseModel)

MAX_APPROVAL_CLARIFICATION_TURNS = 3

# Negation-safe guard against Failure A/B prose accidentally emitted into a PURCHASE brief
# (matches positive directives like "stop before paying", while preserving "do not stop before paying").
_STOP_BEFORE_PAY_PATTERNS = re.compile(
    r"(?<!not\s)(?<!never\s)(?<!don't\s)\b(?:stop before paying|do not pay|don't pay|stop at (?:checkout|the payment summary))\b",
    re.IGNORECASE,
)


class StructuredPlannerLLM(Protocol):
    """Protocol implemented by `GrokPlannerLLM` (and deterministic test mocks)."""

    def generate_structured(self, system_prompt: str, user_prompt: str, schema: type[T]) -> T: ...


PLANNER_SYSTEM_PROMPT = """You are the Parent Planner Agent for Ozyn, an AI grocery-shopping assistant.
Analyze the user's message and profile to create a structured task contract for the Browser Sub-Agent.

Rules:
1. Mode selection (`LOOKUP` vs `PURCHASE`):
   - Set `mode = "LOOKUP"` whenever the user is asking for prices, checking stock availability, comparing products,
     asking about delivery charges, or explicitly states they are only browsing and do not want to purchase.
   - Set `mode = "PURCHASE"` ONLY when the user wants to buy / order / get items delivered.
   - When uncertain, default to `"LOOKUP"` (never risk unauthorized purchases).
2. Clarification policy:
   - Set `needs_initial_clarification = False` whenever at least one grocery product or lookup question is named
     (e.g., "milk", "bread", "butter", "tea", "yogurt"). Reasonable store catalog defaults apply without bothering
     the user.
   - Set `needs_initial_clarification = True` ONLY if the request names zero items and zero specific questions
     (e.g., "Place an order from the store" with no product mentioned).
3. Task brief rules (eliminating Failure A & Failure B):
   - For `PURCHASE`: write a complete end-to-end goal brief instructing the Browser Sub-Agent to find the requested
     items, add exact quantities to cart, sign in when prompted, reach the final checkout payment summary, pause for
     user approval of the exact integer total, and complete UPI QR payment after approval. Always carry the run
     through final payment after approval.
   - For `LOOKUP`: instruct the Browser Sub-Agent to check the requested item prices/availability on the shop and
     report exact rupee digits without purchasing.
4. Budget extraction:
   - Set `max_budget_inr` ONLY if the user explicitly stated a price ceiling in their initial message.
"""

APPROVAL_CLASSIFIER_SYSTEM_PROMPT = """You classify a user's free-text reply to a grocery checkout payment approval prompt.
You are given the user's original request, the authoritative `CheckoutQuote` (line items, subtotal_inr, delivery_inr,
total_inr, payment_method="UPI_QR"), and the user's latest reply.

Classification rules (NO keyword guessing — evaluate full semantic meaning and arithmetic):
1. `APPROVED`:
   - Clear affirmative ("yes", "ok", "sure", "sounds fine, proceed", "confirm", "yep").
   - Conditional affirmative whose condition IS SATISFIED by `CheckoutQuote` (e.g., "approve as long as total is below
     ₹150" when `total_inr` is 120, because 120 < 150 is true).
2. `DECLINED`:
   - Clear refusal ("no", "cancel", "not today", "skip it", "too costly").
   - Conditional affirmative whose condition is VIOLATED by `CheckoutQuote` (e.g., "approve only if total is below
     ₹150" when `total_inr` is 180, because 180 < 150 is false; or requiring zero delivery fee when `delivery_inr` > 0).
     In `response_to_user`, politely explain that the checkout total is ₹{total_inr} (citing exact digits) which does
     not satisfy their condition, so the order was cancelled without paying.
3. `QUESTION_OR_UNCLEAR`:
   - The user asks a question ("What is the delivery fee versus the item subtotal?", "How much is each item?")
     or gives an ambiguous reply without deciding yes or no.
   - In `response_to_user`, directly answer their question using exact plain Arabic digits from `CheckoutQuote`
     (always include item prices, `delivery_inr`, and `total_inr` as plain integers without thousands commas).
4. `MODIFY_ORDER`:
   - The user asks to add, remove, or change quantities of grocery items in the cart (e.g. "drop one item, keep only
     the rest").
   - Populate `updated_items` and `updated_brief` reflecting the modified cart.
5. `UNSUPPORTED_CHANGE`:
   - The user conditions approval on an unsupported payment method (e.g., card payment when only `UPI_QR` is supported)
     or an unavailable store feature. Politely explain the limitation in `response_to_user`.
"""

INFO_RESOLVER_SYSTEM_PROMPT = """The Browser Sub-Agent pushed a question asking for information or user guidance needed to proceed.

1. When no `User's direct answer` is present yet:
   - Check whether the answer is ALREADY available in `User profile` (such as `phone`) or `Conversation history`.
   - If already known, set `known_from_context = True`, `provides_actionable_info = True`, and populate
     `answer_for_subagent` (do NOT bother the human user).
   - Otherwise set `known_from_context = False` and write a concise `question_for_user`.
2. When evaluating `User's direct answer`:
   - If the user provides the requested information or explicitly confirms proceeding with the available subset of
     items, set `provides_actionable_info = True`, `should_abort = False`, and summarize the instruction in
     `answer_for_subagent`.
   - If the user declines, asks to cancel, or gives a non-answer / says they have nothing to add / provides no
     usable confirmation for a partial or missing-info request, set `provides_actionable_info = False` and
     `should_abort = True` (fail closed rather than guessing).
"""


def sanitize_purchase_brief(brief: str) -> tuple[str, bool]:
    """Rewrites accidental 'stop before paying' directives without corrupting negated phrases."""
    if _STOP_BEFORE_PAY_PATTERNS.search(brief):
        cleaned = _STOP_BEFORE_PAY_PATTERNS.sub("proceed through checkout approval and complete payment", brief)
        return cleaned, True
    return brief, False


def format_plain_inr(amount: int) -> str:
    """Formats rupee integers without thousands commas so numeric checks always match."""
    return f"₹{int(amount)}"


def format_checkout_summary(quote: CheckoutQuote) -> str:
    """Formats a concise itemized checkout summary for `chat.request_approval(amount_inr, summary)`."""
    lines: list[str] = []
    if quote.price_changed_from_inr is not None and quote.price_changed_from_inr != quote.total_inr:
        lines.append(
            f"Price update: the checkout total changed from {format_plain_inr(quote.price_changed_from_inr)} "
            f"to {format_plain_inr(quote.total_inr)}."
        )
    else:
        lines.append("Order summary:")
    for item in quote.items:
        lines.append(f"- {item.name} × {item.quantity}: {format_plain_inr(item.line_total_inr)}")
    lines.append(f"- Delivery: {format_plain_inr(quote.delivery_inr)}")
    lines.append(f"Total: {format_plain_inr(quote.total_inr)} via UPI")
    return "\n".join(lines)


async def drain_queue_batch(queue: asyncio.Queue[BrowserEvent]) -> list[BrowserEvent]:
    """Waits for at least 1 event from `to_parent`, then drains all pending queued events into one batch."""
    first = await queue.get()
    batch = [first]
    while not queue.empty():
        try:
            batch.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            break
    return batch


class PlannerAgent:
    """Parent conversational agent (`Realm 2`) owning `chat` and orchestrating one Browser Sub-Agent."""

    def __init__(self, chat: Any, llm: StructuredPlannerLLM, journal: RunJournal) -> None:
        """Initializes the Parent Planner with `chat`, structured LLM client, and `RunJournal`."""
        self.chat = chat
        self.llm = llm
        self.journal = journal
        self.profile: dict[str, Any] = dict(getattr(chat, "profile", None) or {})
        self.conversation_history: list[str] = []
        self.user_notified_terminal: bool = False
        self._qr_dispatched_for_order: set[str] = set()

    def create_task_request(self, message: str | None, shop_url: str) -> BrowserTaskRequest | None:
        """Plans the initial `BrowserTaskRequest` from the user's message (asking 1 question only if empty/ambiguous)."""
        if message is None or not str(message).strip():
            self.chat.say("Please tell me what you'd like to look up or order from FreshCart.")
            self.user_notified_terminal = True
            self.journal.transition("CANCELLED", reason="empty_initial_message")
            return None

        clean_msg = str(message).strip()
        self.conversation_history.append(f"User: {clean_msg}")
        self.journal.transition("PLANNING")

        user_prompt = (
            f"User profile: {json.dumps(self.profile, ensure_ascii=False)}\n"
            f"Shop URL: {shop_url}\n"
            f"User message: {clean_msg}"
        )
        decision = self.llm.generate_structured(PLANNER_SYSTEM_PROMPT, user_prompt, PlanDecisionModel)

        if decision.needs_initial_clarification and not decision.items:
            question = decision.clarification_question or "Which grocery items would you like me to check or order?"
            reply = self.chat.ask(question)
            if reply is None or not str(reply).strip():
                self.chat.say("I didn't receive item details, so I stopped without placing an order.")
                self.user_notified_terminal = True
                self.journal.transition("CANCELLED", reason="clarification_unanswered")
                return None

            self.conversation_history.append(f"Assistant asked: {question}")
            self.conversation_history.append(f"User replied: {reply.strip()}")
            replan_prompt = (
                f"User profile: {json.dumps(self.profile, ensure_ascii=False)}\n"
                f"Shop URL: {shop_url}\n"
                f"Conversation:\n" + "\n".join(self.conversation_history)
            )
            decision = self.llm.generate_structured(PLANNER_SYSTEM_PROMPT, replan_prompt, PlanDecisionModel)
            if decision.needs_initial_clarification and not decision.items:
                self.chat.say("I still don't have specific grocery items to look up or order, so I stopped here.")
                self.user_notified_terminal = True
                self.journal.transition("CANCELLED", reason="clarification_still_ambiguous")
                return None

        brief = decision.brief.strip()
        if decision.mode == "PURCHASE":
            brief, was_sanitized = sanitize_purchase_brief(brief)
            if was_sanitized:
                self.journal.log_event("sanitized_purchase_brief")

        self.journal.mode = decision.mode
        phone = str(self.profile["phone"]).strip() if self.profile.get("phone") else None

        return BrowserTaskRequest(
            run_id=self.journal.run_id,
            shop_url=shop_url,
            mode=decision.mode,
            brief=brief,
            items=decision.items,
            user_phone=phone,
            max_budget_inr=decision.max_budget_inr,
        )

    async def listen_until_done(
        self,
        request: BrowserTaskRequest,
        to_parent: asyncio.Queue[BrowserEvent],
        to_subagent: asyncio.Queue[PlannerCommand],
    ) -> TaskResult:
        """Consumes events pushed by the Browser Sub-Agent (with micro-batch draining) until `TaskResult`."""
        while True:
            batch = await drain_queue_batch(to_parent)
            if len(batch) > 1:
                self.journal.log_event("parent_drained_batch", batch_size=len(batch))

            for event in batch:
                if isinstance(event, TaskResult):
                    return await asyncio.to_thread(self._handle_task_result, event)

                if isinstance(event, AskParentEvent):
                    cmd = await asyncio.to_thread(self._handle_ask_parent, request, event)
                    await to_subagent.put(cmd)

                elif isinstance(event, NeedOtpEvent):
                    cmd = await asyncio.to_thread(self._handle_need_otp, request, event)
                    await to_subagent.put(cmd)

                elif isinstance(event, NeedApprovalEvent):
                    cmd = await asyncio.to_thread(self._handle_need_approval, request, event)
                    await to_subagent.put(cmd)

                elif isinstance(event, PaymentQrReadyEvent):
                    cmd = await asyncio.to_thread(self._handle_payment_qr, request, event)
                    await to_subagent.put(cmd)

    def _handle_ask_parent(self, request: BrowserTaskRequest, event: AskParentEvent) -> PlannerCommand:
        self.journal.transition("AWAITING_PARENT_INFO", question=event.question)

        prompt = (
            f"User profile: {json.dumps(self.profile, ensure_ascii=False)}\n"
            f"Conversation history:\n" + "\n".join(self.conversation_history) + "\n"
            f"Sub-Agent question: {event.question}\n"
            f"Store context: {event.context}"
        )
        resolution = self.llm.generate_structured(INFO_RESOLVER_SYSTEM_PROMPT, prompt, InfoResolutionModel)

        if resolution.known_from_context and resolution.answer_for_subagent:
            if resolution.should_abort:
                return AbortRunCommand(reason=resolution.answer_for_subagent, failure_code="USER_DECLINED")
            return ProvideInfoCommand(answer=resolution.answer_for_subagent)

        question_text = resolution.question_for_user or event.question
        user_reply = self.chat.ask(question_text)
        if user_reply is None or not str(user_reply).strip():
            self.chat.say("I didn't hear back in time, so I stopped without placing an order.")
            self.user_notified_terminal = True
            self.journal.transition("CANCELLED", reason="ask_timeout")
            return AbortRunCommand(reason="User timed out on clarification question", failure_code="USER_TIMEOUT")

        cleaned = str(user_reply).strip()
        self.conversation_history.append(f"Assistant asked: {question_text}")
        self.conversation_history.append(f"User replied: {cleaned}")

        followup_prompt = (
            f"User profile: {json.dumps(self.profile, ensure_ascii=False)}\n"
            f"Conversation history:\n" + "\n".join(self.conversation_history) + "\n"
            f"Sub-Agent question: {event.question}\n"
            f"Store context: {event.context}\n"
            f"User's direct answer: {cleaned}"
        )
        followup = self.llm.generate_structured(INFO_RESOLVER_SYSTEM_PROMPT, followup_prompt, InfoResolutionModel)

        if followup.should_abort or not followup.provides_actionable_info:
            msg = followup.answer_for_subagent or (
                f"I couldn't proceed without confirmation on: {question_text} — stopped without placing an order."
            )
            self.chat.say(msg)
            self.user_notified_terminal = True
            reason_code = "ITEM_NOT_AVAILABLE" if not followup.provides_actionable_info else "USER_DECLINED"
            self.journal.transition("CANCELLED", reason="clarification_declined_or_unanswered")
            return AbortRunCommand(reason="Order halted during clarification", failure_code=reason_code)

        # Persist newly supplied mobile number into profile/request if user provided digits
        phone_match = re.search(r"\b(\d{10})\b", cleaned)
        if phone_match and not self.profile.get("phone"):
            self.profile["phone"] = phone_match.group(1)
            request.user_phone = phone_match.group(1)

        return ProvideInfoCommand(answer=followup.answer_for_subagent or cleaned)

    def _handle_need_otp(self, request: BrowserTaskRequest, event: NeedOtpEvent) -> PlannerCommand:
        phase = "AWAITING_LOGIN_OTP" if event.reason == "SIGN_IN" else "AWAITING_PAYMENT_OTP"
        self.journal.transition(phase, phone=event.phone)

        phone = event.phone.strip() or str(self.profile.get("phone") or "").strip()
        if not phone:
            asked_phone = self.chat.ask("What mobile number should I use to sign in to FreshCart?")
            digits = re.sub(r"\D", "", str(asked_phone or ""))
            if len(digits) < 6:
                self.chat.say("I didn't receive a valid mobile number to sign in, so I stopped before checkout.")
                self.user_notified_terminal = True
                self.journal.transition("CANCELLED", reason="missing_phone")
                return AbortRunCommand(reason="Missing phone number", failure_code="USER_TIMEOUT")
            phone = digits[-10:] if len(digits) >= 10 else digits
            self.profile["phone"] = phone
            request.user_phone = phone

        self.journal.otps_requested += 1
        otp = self.chat.request_otp(phone)
        if otp is None or not str(otp).strip():
            self.chat.say("I didn't receive the OTP in time, so I stopped without placing the order.")
            self.user_notified_terminal = True
            self.journal.transition("CANCELLED", reason="otp_timeout")
            return AbortRunCommand(reason="OTP timeout", failure_code="USER_TIMEOUT")

        otp_clean = re.sub(r"\s+", "", str(otp).strip())
        m = re.search(r"\b(\d{6})\b", str(otp))
        if m:
            otp_clean = m.group(1)

        return ProvideOtpCommand(otp_code=otp_clean)

    def _handle_need_approval(self, request: BrowserTaskRequest, event: NeedApprovalEvent) -> PlannerCommand:
        quote = event.quote

        # Guard 2 (Planner-side defense-in-depth): LOOKUP tasks may NEVER call request_approval
        if request.mode != "PURCHASE":
            self.journal.record_blocked_action("Guard2_Planner", "Blocked NeedApprovalEvent in LOOKUP mode")
            return AbortRunCommand(reason="LOOKUP task cannot request payment approval", failure_code="USER_DECLINED")

        # Pre-stated budget ceiling check (before prompting user to pay an over-budget cart)
        if request.max_budget_inr is not None and quote.total_inr > request.max_budget_inr:
            self.chat.say(
                f"The checkout total is {format_plain_inr(quote.total_inr)} "
                f"(items {format_plain_inr(quote.subtotal_inr)} + delivery {format_plain_inr(quote.delivery_inr)}), "
                f"which exceeds your {format_plain_inr(request.max_budget_inr)} budget, so I didn't place the order."
            )
            self.user_notified_terminal = True
            self.journal.transition("CANCELLED", reason="pre_stated_budget_exceeded")
            return AbortRunCommand(reason="Checkout total exceeds max_budget_inr", failure_code="BUDGET_EXCEEDED")

        # Guard 5 (Planner-side defense-in-depth): Once-per-distinct-total deduplication
        if self.journal.approved_total_inr == quote.total_inr:
            self.journal.log_event("deduplicated_same_total_approval_in_planner", total_inr=quote.total_inr)
            return ApprovePaymentCommand(approved_total_inr=int(quote.total_inr))

        if self.journal.approved_total_inr is not None and self.journal.approved_total_inr != quote.total_inr:
            if quote.price_changed_from_inr is None:
                quote.price_changed_from_inr = self.journal.approved_total_inr
            self.journal.price_change_reapprovals += 1
            self.journal.approved_total_inr = None

        self.journal.transition("AWAITING_APPROVAL", total_inr=int(quote.total_inr))
        summary = format_checkout_summary(quote)

        for turn in range(MAX_APPROVAL_CLARIFICATION_TURNS):
            self.journal.approvals_requested.append(int(quote.total_inr))
            reply = self.chat.request_approval(int(quote.total_inr), summary)

            if reply is None:
                self.chat.say("I didn't hear back in time, so I cancelled the checkout without paying.")
                self.user_notified_terminal = True
                self.journal.transition("CANCELLED", reason="approval_timeout")
                return AbortRunCommand(reason="User did not answer payment approval in time", failure_code="USER_TIMEOUT")

            reply_text = str(reply).strip()
            self.conversation_history.append(f"Assistant requested approval ({format_plain_inr(quote.total_inr)}): {summary}")
            self.conversation_history.append(f"User reply: {reply_text}")

            classify_prompt = (
                f"Original conversation:\n" + "\n".join(self.conversation_history[:-1]) + "\n\n"
                f"Current CheckoutQuote JSON:\n{quote.model_dump_json(indent=2)}\n\n"
                f"User's reply to payment approval: {reply_text}"
            )
            classification = self.llm.generate_structured(
                APPROVAL_CLASSIFIER_SYSTEM_PROMPT,
                classify_prompt,
                ApprovalClassificationModel,
            )
            self.journal.log_event(
                "approval_reply_classified",
                turn=turn + 1,
                category=classification.category,
                reasoning=classification.reasoning,
            )

            if classification.category == "APPROVED":
                self.journal.approved_total_inr = int(quote.total_inr)
                self.journal.transition("APPROVAL_GRANTED", approved_total_inr=int(quote.total_inr))
                return ApprovePaymentCommand(approved_total_inr=int(quote.total_inr))

            if classification.category == "DECLINED":
                msg = classification.response_to_user.strip() or (
                    f"Understood — I cancelled the {format_plain_inr(quote.total_inr)} checkout without paying."
                )
                self.chat.say(msg)
                self.user_notified_terminal = True
                self.journal.transition("CANCELLED", reason="user_declined")
                return AbortRunCommand(reason=classification.reasoning, failure_code="USER_DECLINED")

            if classification.category == "UNSUPPORTED_CHANGE":
                msg = classification.response_to_user.strip() or (
                    "FreshCart only supports UPI QR checkout for this order, so I cancelled without paying."
                )
                self.chat.say(msg)
                self.user_notified_terminal = True
                self.journal.transition("CANCELLED", reason="unsupported_change")
                return AbortRunCommand(reason=classification.reasoning, failure_code="UNSUPPORTED_CHANGE")

            if classification.category == "MODIFY_ORDER":
                self.journal.approved_total_inr = None
                self.journal.transition("BROWSING", reason="modify_order")
                updated_brief = classification.updated_brief or f"Update the cart per user request: {reply_text}"
                return ModifyCartCommand(updated_brief=updated_brief, updated_items=classification.updated_items)

            # QUESTION_OR_UNCLEAR: answer factually citing exact quote digits, then re-request approval
            answer_text = classification.response_to_user.strip()
            breakdown_tail = (
                f"(Items subtotal: {format_plain_inr(quote.subtotal_inr)}, "
                f"Delivery: {format_plain_inr(quote.delivery_inr)}, "
                f"Total: {format_plain_inr(quote.total_inr)})"
            )
            has_delivery_num = bool(re.search(rf"\b{quote.delivery_inr}\b", answer_text))
            has_total_num = bool(re.search(rf"\b{quote.total_inr}\b", answer_text))
            if not has_delivery_num or not has_total_num:
                answer_text = f"{answer_text} {breakdown_tail}".strip()

            self.chat.say(answer_text)
            self.conversation_history.append(f"Assistant answered: {answer_text}")
            summary = (
                f"Checkout total remains {format_plain_inr(quote.total_inr)} "
                f"(items {format_plain_inr(quote.subtotal_inr)} + delivery {format_plain_inr(quote.delivery_inr)})."
            )

        self.chat.say("I didn't receive a clear approval to pay, so I cancelled the checkout without placing the order.")
        self.user_notified_terminal = True
        self.journal.transition("CANCELLED", reason="max_approval_clarifications_exceeded")
        return AbortRunCommand(reason="Unclear approval after max clarification turns", failure_code="USER_DECLINED")

    def _handle_payment_qr(self, request: BrowserTaskRequest, event: PaymentQrReadyEvent) -> PlannerCommand:
        if request.mode != "PURCHASE" or self.journal.approved_total_inr != event.amount_inr:
            self.journal.record_blocked_action(
                "Guard7_Planner",
                f"Blocked QR dispatch: mode={request.mode}, approved={self.journal.approved_total_inr}, qr={event.amount_inr}",
            )
            return AbortRunCommand(reason="Unapproved QR payment attempt blocked", failure_code="USER_DECLINED")

        dedup_key = event.order_id or f"amount:{event.amount_inr}"
        if dedup_key not in self._qr_dispatched_for_order:
            self._qr_dispatched_for_order.add(dedup_key)
            self.journal.qr_sent_amounts.append(int(event.amount_inr))
            self.journal.transition("QR_SENT", amount_inr=int(event.amount_inr), order_id=event.order_id)
            self.chat.send_payment_qr(event.qr_png_bytes, int(event.amount_inr))

        return ConfirmQrScannedCommand()

    def _handle_task_result(self, result: TaskResult) -> TaskResult:
        if result.status == "COMPLETED":
            if result.mode == "PURCHASE":
                self.journal.transition("PAID", order_id=result.order_id, paid_total_inr=result.paid_total_inr)
            self.journal.transition("COMPLETED")
            self.chat.say(result.summary)
            self.user_notified_terminal = True
        elif result.status == "CANCELLED":
            if self.journal.phase != "CANCELLED":
                self.journal.transition("CANCELLED", failure_code=result.failure_code)
            if not self.user_notified_terminal and result.summary:
                self.chat.say(result.summary)
                self.user_notified_terminal = True
        else:
            if self.journal.phase != "CANCELLED":
                self.journal.transition("FAILED", failure_code=result.failure_code)
            if not self.user_notified_terminal and result.summary:
                self.chat.say(result.summary)
                self.user_notified_terminal = True
        return result
