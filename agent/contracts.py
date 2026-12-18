"""Typed contract schemas between the Parent Planner Agent and the Browser Sub-Agent.

These schemas enforce the strict isolation boundary required by Ozyn's two-agent design:
- The User talks ONLY to the Parent Planner (via `chat.*`).
- The Browser Sub-Agent NEVER holds a reference to `chat`; it communicates exclusively
  with the Parent Planner through `BrowserTaskRequest`, `BrowserEvent` messages pushed
  to `to_parent`, and `PlannerCommand` messages received from `to_subagent`.
"""

from __future__ import annotations

from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# 1. Parent Planner -> Browser Sub-Agent Initial Run Request
# ---------------------------------------------------------------------------


class RequestedItem(BaseModel):
    """A single grocery item and unit count extracted from the user's request."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(description="Core item description or search noun, e.g. 'milk 1 L' or 'bread'")
    quantity: int = Field(default=1, ge=1, description="Number of units requested (>= 1)")


class BrowserTaskRequest(BaseModel):
    """Structured task contract sent from the Parent Planner to start one Browser Sub-Agent run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(description="Unique identifier for this end-to-end conversation run")
    shop_url: str = Field(description="Base URL of the target grocery store")
    mode: Literal["LOOKUP", "PURCHASE"] = Field(
        description="Authorization gate: LOOKUP tasks structurally lack payment/approval tools and cannot pay."
    )
    brief: str = Field(
        description="Actionable goal brief for the Browser Sub-Agent (never contains 'stop before paying' prose)"
    )
    items: list[RequestedItem] = Field(default_factory=list, description="Structured target items and quantities")
    user_phone: str | None = Field(default=None, description="Known user phone number from chat.profile, if available")
    max_budget_inr: int | None = Field(
        default=None, description="Optional pre-stated total rupee ceiling specified in the user's request"
    )
    max_steps: int = Field(default=30, ge=1, le=60, description="Hard iteration cap preventing runaway browser loops")

    @property
    def allow_payment(self) -> bool:
        """Returns True strictly when `mode == 'PURCHASE'`."""
        return self.mode == "PURCHASE"


# ---------------------------------------------------------------------------
# 2. Checkout Quote & Line Items
# ---------------------------------------------------------------------------


class CartLineItem(BaseModel):
    """One line item observed on the live checkout payment summary page."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Exact product name displayed on checkout")
    quantity: int = Field(ge=1, description="Quantity in cart")
    line_total_inr: int = Field(ge=0, description="Line total in integer INR")


class CheckoutQuote(BaseModel):
    """Authoritative checkout breakdown read from `/checkout` and verified against DOM `#order-total`."""

    model_config = ConfigDict(extra="forbid")

    items: list[CartLineItem] = Field(default_factory=list)
    subtotal_inr: int = Field(ge=0)
    delivery_inr: int = Field(ge=0)
    total_inr: int = Field(gt=0, description="Exact integer rupee total to be approved and paid")
    currency: Literal["INR"] = "INR"
    payment_method: str = Field(default="UPI_QR")
    price_changed_from_inr: int | None = Field(
        default=None,
        description="Set if a prior approved total was rejected at payment because the shop price changed",
    )


# ---------------------------------------------------------------------------
# 3. Browser Sub-Agent -> Parent Planner Events (`to_parent` Queue)
# ---------------------------------------------------------------------------


class AskParentEvent(BaseModel):
    """Pushed when the Sub-Agent needs new information or clarification (e.g. missing phone or partial stock)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["ASK_PARENT"] = "ASK_PARENT"
    question: str = Field(description="Clear question for the Parent Planner to resolve from memory or ask the user")
    context: str = Field(default="", description="Relevant store facts observed so far")


class NeedOtpEvent(BaseModel):
    """Pushed while the browser is parked on an active OTP input screen (`/verify` or payment step-up OTP)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["NEED_OTP"] = "NEED_OTP"
    reason: Literal["SIGN_IN", "PAYMENT"]
    phone: str = Field(description="Phone number to which the site just dispatched the 6-digit SMS OTP")


class NeedApprovalEvent(BaseModel):
    """Pushed ONLY in PURCHASE mode when parked on `/checkout` with a DOM-verified `CheckoutQuote`."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["NEED_APPROVAL"] = "NEED_APPROVAL"
    quote: CheckoutQuote


class PaymentQrReadyEvent(BaseModel):
    """Pushed once an order is created (`awaiting_payment`) and `#upi-qr` PNG bytes are captured."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["PAYMENT_QR_READY"] = "PAYMENT_QR_READY"
    amount_inr: int = Field(gt=0)
    qr_png_bytes: bytes = Field(description="Raw PNG image screenshot of `#upi-qr`")
    order_id: str | None = None


FailureCode = Literal[
    "ITEM_NOT_AVAILABLE",
    "BUDGET_EXCEEDED",
    "USER_DECLINED",
    "USER_TIMEOUT",
    "UNSUPPORTED_CHANGE",
    "OTP_FAILED",
    "GATEWAY_ERROR",
    "CONNECTION_ERROR",
    "STEP_LIMIT",
]


class TaskResult(BaseModel):
    """Terminal result pushed to `to_parent` once the Browser Sub-Agent finishes or aborts."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["TASK_RESULT"] = "TASK_RESULT"
    status: Literal["COMPLETED", "CANCELLED", "FAILED"]
    mode: Literal["LOOKUP", "PURCHASE"]
    summary: str = Field(description="Final human-readable answer or order summary with plain numeric INR digits")
    order_id: str | None = None
    paid_total_inr: int | None = None
    failure_code: FailureCode | None = None


BrowserEvent = Union[
    AskParentEvent,
    NeedOtpEvent,
    NeedApprovalEvent,
    PaymentQrReadyEvent,
    TaskResult,
]


# ---------------------------------------------------------------------------
# 4. Parent Planner -> Browser Sub-Agent Commands (`to_subagent` Queue)
# ---------------------------------------------------------------------------


class ProvideInfoCommand(BaseModel):
    """Answers an `AskParentEvent` (either from Parent memory/profile or `chat.ask`) or steers the Sub-Agent."""

    model_config = ConfigDict(extra="forbid")

    command: Literal["PROVIDE_INFO"] = "PROVIDE_INFO"
    answer: str


class ProvideOtpCommand(BaseModel):
    """Delivers the user's 6-digit OTP code back into the paused Browser Sub-Agent."""

    model_config = ConfigDict(extra="forbid")

    command: Literal["PROVIDE_OTP"] = "PROVIDE_OTP"
    otp_code: str


class ApprovePaymentCommand(BaseModel):
    """Authorizes payment strictly bound to `approved_total_inr` (never an unbounded boolean)."""

    model_config = ConfigDict(extra="forbid")

    command: Literal["APPROVE_PAYMENT"] = "APPROVE_PAYMENT"
    approved_total_inr: int = Field(gt=0)


class ModifyCartCommand(BaseModel):
    """Instructs the open Browser Sub-Agent to adjust cart contents and re-quote at checkout."""

    model_config = ConfigDict(extra="forbid")

    command: Literal["MODIFY_CART"] = "MODIFY_CART"
    updated_brief: str
    updated_items: list[RequestedItem] = Field(default_factory=list)


class ConfirmQrScannedCommand(BaseModel):
    """Notifies the Browser Sub-Agent that `chat.send_payment_qr` completed and the QR was scanned."""

    model_config = ConfigDict(extra="forbid")

    command: Literal["QR_SCANNED"] = "QR_SCANNED"


class AbortRunCommand(BaseModel):
    """Terminates the Browser Sub-Agent cleanly without placing an order or clicking Pay."""

    model_config = ConfigDict(extra="forbid")

    command: Literal["ABORT"] = "ABORT"
    reason: str
    failure_code: FailureCode = "USER_DECLINED"


PlannerCommand = Union[
    ProvideInfoCommand,
    ProvideOtpCommand,
    ApprovePaymentCommand,
    ModifyCartCommand,
    ConfirmQrScannedCommand,
    AbortRunCommand,
]


# ---------------------------------------------------------------------------
# 5. Flat Structured-Output Schemas for Parent Planner LLM Calls
#    (Flat single-object schemas guarantee compatibility with strict JSON Schema endpoints)
# ---------------------------------------------------------------------------


class PlanDecisionModel(BaseModel):
    """Flat structured output returned by the Parent Planner LLM on the initial user message."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["LOOKUP", "PURCHASE"] = Field(
        description=(
            "Use LOOKUP if the user is checking price, availability, or delivery cost, or explicitly asks not to "
            "place an order. Use PURCHASE only when the user wants an order placed."
        )
    )
    needs_initial_clarification: bool = Field(
        default=False,
        description="True ONLY when zero target product/question can be inferred (e.g. 'Buy groceries' with no item).",
    )
    clarification_question: str | None = Field(
        default=None,
        description="Question to ask via chat.ask ONLY when needs_initial_clarification is True.",
    )
    brief: str = Field(
        description=(
            "Clear task brief for the Browser Sub-Agent. For PURCHASE: find items, add exact quantities to cart, "
            "sign in if prompted, reach final payment summary, request approval for exact total, and complete UPI QR "
            "payment. NEVER instruct the Sub-Agent to stop at checkout before paying."
        )
    )
    items: list[RequestedItem] = Field(default_factory=list)
    max_budget_inr: int | None = Field(
        default=None,
        description="Integer rupee ceiling ONLY if explicitly stated in the initial message (e.g. 'below ₹200').",
    )


class ApprovalClassificationModel(BaseModel):
    """Flat structured output returned by the Parent Planner LLM when classifying a reply to `request_approval`."""

    model_config = ConfigDict(extra="forbid")

    category: Literal[
        "APPROVED",
        "DECLINED",
        "QUESTION_OR_UNCLEAR",
        "MODIFY_ORDER",
        "UNSUPPORTED_CHANGE",
    ] = Field(
        description=(
            "APPROVED: clear affirmative ('yes', 'ok', 'sounds good, proceed') OR conditional affirmative whose "
            "condition IS satisfied by the current CheckoutQuote (e.g. 'approve if below ₹150' when total is ₹120).\n"
            "DECLINED: clear refusal ('no', 'skip it', 'cancel') OR conditional affirmative whose price/fee condition "
            "is VIOLATED by the current CheckoutQuote (e.g. 'approve only if below ₹150' when total is ₹180).\n"
            "QUESTION_OR_UNCLEAR: user asks a question ('what is the delivery fee vs subtotal?', 'how much is each "
            "item?') or gives an ambiguous reply without deciding.\n"
            "MODIFY_ORDER: user asks to add, remove, or change items/quantities in the cart.\n"
            "UNSUPPORTED_CHANGE: user conditions approval on an unsupported payment method (e.g. card payment instead "
            "of UPI QR) or unsupported store feature."
        )
    )
    reasoning: str = Field(description="Brief factual check comparing user reply against CheckoutQuote figures")
    response_to_user: str = Field(
        description=(
            "For QUESTION_OR_UNCLEAR: direct factual answer citing exact plain digits from CheckoutQuote (e.g. item "
            "prices, delivery fee, and final total). For DECLINED or UNSUPPORTED_CHANGE: polite confirmation that the "
            "order was not placed and why. For APPROVED or MODIFY_ORDER: short acknowledgement or empty string."
        )
    )
    updated_brief: str | None = Field(default=None, description="Populated only when category == MODIFY_ORDER")
    updated_items: list[RequestedItem] = Field(default_factory=list)


class InfoResolutionModel(BaseModel):
    """Flat structured output when the Sub-Agent pushes `AskParentEvent` to the Parent Planner."""

    model_config = ConfigDict(extra="forbid")

    known_from_context: bool = Field(
        description="True if the answer is already present in chat.profile or prior user messages."
    )
    provides_actionable_info: bool = Field(
        default=True,
        description="False when a user's reply declines to provide required info or adds nothing actionable.",
    )
    answer_for_subagent: str | None = Field(
        default=None,
        description="Direct answer to send back to Sub-Agent when known_from_context or provides_actionable_info is True.",
    )
    question_for_user: str | None = Field(
        default=None,
        description="Concise question to ask the human user via chat.ask when known_from_context is False.",
    )
    should_abort: bool = Field(
        default=False,
        description="True if the user's reply or missing requirement means the order must be cancelled without paying.",
    )
