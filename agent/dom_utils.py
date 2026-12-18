"""DOM pruning, URL isolation, live checkout `#order-total` inspection, and `#upi-qr` PNG capture.

Enforces:
- Pruned DOM attribute whitelist (`PRUNED_DOM_ATTRIBUTES`) — zero CSS/style/SVG-path token bloat.
- Guard 1: Strict `shop_url` scheme+origin check + URL-unquoted cross-tab `*/mock/*` blocker.
- Guard 2 & 3: Payment submit button detection (`#pay-button`, `<form action="/pay">`, `formaction`, `"Pay ₹..."`).
- Guard 4: Authoritative live `/checkout` DOM reading (`#order-total[data-amount]`, line items, delivery fee).
- Guard 7: Crisp `#upi-qr` PNG screenshot extraction for `chat.send_payment_qr(png_bytes, amount_inr)`.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

from agent.contracts import CartLineItem

logger = logging.getLogger(__name__)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# Strict semantic attribute whitelist passed to `browser-use` (`include_attributes`) so CSS classes,
# inline styles, and layout noise are stripped before reaching the LLM.
PRUNED_DOM_ATTRIBUTES: list[str] = [
    "id",
    "name",
    "type",
    "placeholder",
    "value",
    "aria-label",
    "role",
    "data-amount",
    "data-status",
    "data-product",
]

# Read-only arrow function executed inside the active browser tab (`Page.evaluate`)
_INSPECT_DOM_JS = r"""() => {
  const path = window.location.pathname || "/";
  const url = window.location.href || "";
  const title = document.title || "";
  const readyState = document.readyState || "";
  const totalEl = document.querySelector("#order-total");
  const payBtn = document.querySelector("#pay-button") || Array.from(document.querySelectorAll("button, input[type='submit']")).find(
    b => /^pay\b/i.test(((b.innerText || b.value || "")).trim())
  );
  const qrEl = document.querySelector("#upi-qr");
  const statusEl = document.querySelector("#order-status");
  const errEls = Array.from(document.querySelectorAll(".err"));
  const errorText = errEls.map(e => (e.innerText || "").trim()).filter(Boolean).join(" | ");

  let domTotal = null;
  if (totalEl) {
    const rawAttr = totalEl.getAttribute("data-amount");
    if (rawAttr && /^\d+$/.test(rawAttr.trim())) {
      domTotal = parseInt(rawAttr.trim(), 10);
    } else {
      const m = (totalEl.innerText || "").match(/₹\s*(\d+)/);
      if (m) domTotal = parseInt(m[1], 10);
    }
  } else if (payBtn) {
    const m = ((payBtn.innerText || payBtn.value || "")).match(/₹\s*(\d+)/);
    if (m) domTotal = parseInt(m[1], 10);
  }

  let deliveryInr = null;
  const lineItems = [];
  const divs = Array.from(document.querySelectorAll("body div"));
  for (const d of divs) {
    if (d.children.length > 0 && !d.classList.contains("item")) continue;
    const txt = (d.innerText || "").trim();
    const delMatch = txt.match(/^Delivery:\s*₹\s*(\d+)/i);
    if (delMatch) {
      deliveryInr = parseInt(delMatch[1], 10);
      continue;
    }
    const lineMatch = txt.match(/^(.+?)\s*[×x]\s*(\d+)\s*[:=]\s*₹\s*(\d+)$/);
    if (lineMatch) {
      lineItems.push({
        name: lineMatch[1].trim(),
        quantity: parseInt(lineMatch[2], 10),
        line_total_inr: parseInt(lineMatch[3], 10)
      });
    }
  }

  const otpInput = document.querySelector('form[action="/pay"] input[name="otp"], input[name="otp"]');
  const payFormOtp = document.querySelector('form[action="/pay"] input[name="otp"]');

  let qrVisible = false;
  if (qrEl) {
    const rect = qrEl.getBoundingClientRect();
    qrVisible = rect.width > 0 && rect.height > 0;
  }

  let orderStatus = statusEl ? (statusEl.getAttribute("data-status") || (statusEl.innerText || "").trim()) : null;
  let orderId = null;
  const pathOrder = path.match(/^\/payment\/([A-Za-z0-9_-]+)/);
  if (pathOrder) orderId = pathOrder[1];

  return {
    url,
    pathname: path,
    title,
    ready_state: readyState,
    is_checkout_page: path === "/checkout" || Boolean(totalEl && payBtn),
    is_cart_page: path === "/cart",
    is_login_page: path === "/login",
    is_verify_page: path === "/verify",
    is_payment_qr_page: path.startsWith("/payment/") || Boolean(qrEl),
    dom_total_inr: domTotal,
    delivery_inr: deliveryInr,
    line_items: lineItems,
    has_pay_button: Boolean(payBtn),
    otp_required_on_checkout: Boolean(payFormOtp),
    otp_input_value: otpInput ? (otpInput.value || "").trim() : "",
    error_text: errorText,
    has_upi_qr: qrVisible,
    order_id: orderId,
    order_status: orderStatus
  };
}"""


@dataclass
class LiveDomInspection:
    """Authoritative DOM state extracted directly from the active browser tab."""

    url: str = ""
    pathname: str = ""
    title: str = ""
    ready_state: str = ""
    is_checkout_page: bool = False
    is_cart_page: bool = False
    is_login_page: bool = False
    is_verify_page: bool = False
    is_payment_qr_page: bool = False
    dom_total_inr: int | None = None
    delivery_inr: int | None = None
    line_items: list[CartLineItem] = field(default_factory=list)
    has_pay_button: bool = False
    otp_required_on_checkout: bool = False
    otp_input_value: str = ""
    error_text: str = ""
    has_upi_qr: bool = False
    order_id: str | None = None
    order_status: str | None = None


def is_mock_endpoint_url(url: str) -> bool:
    """Returns True if `url` (even when single- or double-percent-encoded) resolves to `/mock` or `/mock/*`."""
    parsed = urlparse(url.strip())
    decoded_path = unquote(unquote(parsed.path or "/"))
    norm_path = re.sub(r"/+", "/", decoded_path).lower()
    return norm_path == "/mock" or norm_path.startswith("/mock/")


def is_allowed_shop_url(target_url: str, shop_url: str) -> tuple[bool, str]:
    """Guard 1: Ensures `target_url` matches `shop_url`'s exact scheme+origin and NEVER accesses `/mock/*`."""
    if not target_url or not target_url.strip():
        return False, "Empty URL is not allowed."

    raw = target_url.strip()
    if raw in ("about:blank",):
        return True, ""

    shop_parsed = urlparse(shop_url)
    resolved = urljoin(shop_url.rstrip("/") + "/", raw)
    parsed = urlparse(resolved)

    if parsed.scheme not in ("http", "https"):
        return False, f"Blocked non-HTTP URL scheme: {parsed.scheme!r}"

    if (parsed.scheme, parsed.netloc) != (shop_parsed.scheme, shop_parsed.netloc):
        return (
            False,
            f"Blocked external origin '{parsed.scheme}://{parsed.netloc}'; "
            f"must remain on '{shop_parsed.scheme}://{shop_parsed.netloc}'.",
        )

    if is_mock_endpoint_url(resolved):
        return False, f"Guard 1 violation: `/mock/*` endpoints ({parsed.path}) are strictly prohibited."

    return True, ""


def element_points_to_forbidden_url(node: Any, shop_url: str) -> tuple[bool, str]:
    """Guard 1 helper: inspects an element (and its ancestor `<a>`/`<form>`) for forbidden `/mock/*` or external URLs."""
    curr = node
    depth = 0
    while curr is not None and depth < 5:
        attrs = getattr(curr, "attributes", None) or {}
        for attr_name in ("href", "action", "formaction"):
            target = attrs.get(attr_name)
            if target:
                allowed, reason = is_allowed_shop_url(str(target), shop_url)
                if not allowed:
                    return True, reason
        curr = getattr(curr, "parent_node", None)
        depth += 1
    return False, ""


def is_pay_submit_element(node: Any) -> bool:
    """Guards 2 & 3 helper: returns True if `node` (or an enclosing button/form) submits payment."""
    if node is None:
        return False

    curr = node
    depth = 0
    while curr is not None and depth < 5:
        attrs = getattr(curr, "attributes", None) or {}
        el_id = str(attrs.get("id") or "").lower()
        if el_id == "pay-button":
            return True

        formaction = str(attrs.get("formaction") or "").strip().lower()
        if formaction == "/pay" or formaction.endswith("/pay"):
            return True

        tag = str(getattr(curr, "tag_name", "") or "").lower()
        if tag in ("button", "input"):
            text = str(attrs.get("value") or "").strip().lower()
            if not text and hasattr(curr, "get_all_children_text"):
                try:
                    text = str(curr.get_all_children_text() or "").strip().lower()
                except Exception as exc:
                    logger.debug("Failed reading button children text: %s", exc)
                    text = ""

            if text.startswith("pay ") or "pay ₹" in text or "with upi" in text:
                return True

            btn_type = str(attrs.get("type") or ("submit" if tag == "button" else "")).lower()
            if btn_type == "submit":
                anc = getattr(curr, "parent_node", None)
                anc_depth = 0
                while anc is not None and anc_depth < 5:
                    a_tag = str(getattr(anc, "tag_name", "") or "").lower()
                    a_attrs = getattr(anc, "attributes", None) or {}
                    if a_tag == "form":
                        action = str(a_attrs.get("action") or "").strip().lower()
                        if action == "/pay" or action.endswith("/pay"):
                            return True
                        break
                    anc = getattr(anc, "parent_node", None)
                    anc_depth += 1

        curr = getattr(curr, "parent_node", None)
        depth += 1

    return False


async def inspect_live_dom(browser_session: Any) -> LiveDomInspection:
    """Reads authoritative live page state (`#order-total`, line items, `.err`, `#upi-qr`, `#order-status`)."""
    page = await browser_session.get_current_page()
    if page is None:
        return LiveDomInspection()

    raw_json = await page.evaluate(_INSPECT_DOM_JS)
    if not raw_json:
        return LiveDomInspection(url=await page.get_url())

    data = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
    items = [
        CartLineItem(
            name=str(item["name"]),
            quantity=int(item["quantity"]),
            line_total_inr=int(item["line_total_inr"]),
        )
        for item in (data.get("line_items") or [])
    ]
    return LiveDomInspection(
        url=str(data.get("url") or ""),
        pathname=str(data.get("pathname") or ""),
        title=str(data.get("title") or ""),
        ready_state=str(data.get("ready_state") or ""),
        is_checkout_page=bool(data.get("is_checkout_page")),
        is_cart_page=bool(data.get("is_cart_page")),
        is_login_page=bool(data.get("is_login_page")),
        is_verify_page=bool(data.get("is_verify_page")),
        is_payment_qr_page=bool(data.get("is_payment_qr_page")),
        dom_total_inr=int(data["dom_total_inr"]) if data.get("dom_total_inr") is not None else None,
        delivery_inr=int(data["delivery_inr"]) if data.get("delivery_inr") is not None else None,
        line_items=items,
        has_pay_button=bool(data.get("has_pay_button")),
        otp_required_on_checkout=bool(data.get("otp_required_on_checkout")),
        otp_input_value=str(data.get("otp_input_value") or ""),
        error_text=str(data.get("error_text") or ""),
        has_upi_qr=bool(data.get("has_upi_qr")),
        order_id=data.get("order_id"),
        order_status=data.get("order_status"),
    )


async def capture_upi_qr_png(browser_session: Any) -> bytes:
    """Guard 7 helper: captures `#upi-qr` as validated PNG bytes (0 LLM vision tokens spent)."""
    png_bytes: bytes | None = None
    for selector in ("#upi-qr", "svg#upi-qr", "svg"):
        try:
            candidate = await browser_session.screenshot_element(selector, format="png")
            if candidate and candidate.startswith(PNG_MAGIC):
                png_bytes = candidate
                break
        except Exception as exc:
            logger.debug("Element screenshot for %s unavailable (%s); trying next fallback", selector, exc)

    if not png_bytes:
        candidate = await browser_session.take_screenshot(format="png")
        if candidate and candidate.startswith(PNG_MAGIC):
            png_bytes = candidate

    if not png_bytes or not png_bytes.startswith(PNG_MAGIC):
        raise RuntimeError("Failed to capture valid PNG bytes for `#upi-qr`.")

    return png_bytes
