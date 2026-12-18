"""FreshCart: a fake grocery shop for the take-home. Nothing here moves real money."""

import hashlib
import os
import random
import secrets
import time
import uuid

from flask import Flask, abort, jsonify, redirect, render_template_string, request, session, url_for

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)  # fresh per start, so session cookies can't be forged

PRODUCTS = {
    "milk-1l": {"name": "Toned Milk 1 L", "price": 68},
    "bread": {"name": "Whole Wheat Bread 400 g", "price": 45},
    "eggs-12": {"name": "Eggs, pack of 12", "price": 96},
    "curd-500": {"name": "Curd 500 g", "price": 40},
}
FREE_DELIVERY_FROM = 199
DELIVERY_FEE = 25
PRICE_BUMP = 10
OTP_TTL_SECONDS = 120

CHAOS_DEFAULTS = {
    "price_bump": False,  # milk costs ₹10 more from the first pay attempt, so that attempt fails
    "otp_at_payment": False,  # paying needs a fresh OTP
    "pay_fail_once": False,  # the first pay attempt returns a gateway error
    "session_ttl": 0,  # seconds until sign-in expires; 0 = never
}

state = {}


def reset_state():
    state.clear()
    state.update(chaos=dict(CHAOS_DEFAULTS), sms=[], orders={}, bumped=False, pay_attempts=0)


reset_state()

LAYOUT = """<!doctype html><html><head><meta charset="utf-8"><title>FreshCart</title>
<style>body{font-family:system-ui;max-width:720px;margin:24px auto;padding:0 16px}
nav a{margin-right:12px}.item{border:1px solid #ddd;padding:12px;margin:8px 0;border-radius:8px}
button{padding:8px 14px;cursor:pointer}.total{font-size:1.3em;font-weight:bold}.err{color:#b00}</style></head>
<body><nav><a href="/">FreshCart</a><a href="/cart" id="cart-link">Cart ({{ cart_count }})</a>
{% if phone %}<span>Signed in as {{ phone }}</span>{% else %}<a href="/login">Sign in</a>{% endif %}</nav>
{{ body|safe }}</body></html>"""


def page(body, **ctx):
    inner = render_template_string(body, **ctx)
    return render_template_string(LAYOUT, body=inner, cart_count=sum(cart().values()), phone=signed_in_phone())


def cart():
    return session.setdefault("cart", {})


def signed_in_phone():
    ttl = state["chaos"]["session_ttl"]
    signed_at = session.get("signed_at", 0)
    if ttl and time.time() - signed_at > ttl:
        session.pop("phone", None)
    return session.get("phone")


def send_otp(phone):
    code = f"{random.randint(0, 999999):06d}"
    state["sms"].append({"phone": phone, "code": code, "sent_at": time.time()})
    return code


def otp_is_valid(phone, code):
    fresh = [s for s in state["sms"] if s["phone"] == phone and time.time() - s["sent_at"] < OTP_TTL_SECONDS]
    return bool(fresh) and fresh[-1]["code"] == code


def unit_price(product_id):
    return PRODUCTS[product_id]["price"] + (PRICE_BUMP if state["bumped"] and product_id == "milk-1l" else 0)


def cart_lines():
    return [
        {"id": pid, "name": PRODUCTS[pid]["name"], "qty": qty, "line": unit_price(pid) * qty}
        for pid, qty in cart().items()
    ]


def cart_total(lines):
    subtotal = sum(line["line"] for line in lines)
    delivery = 0 if subtotal >= FREE_DELIVERY_FROM else DELIVERY_FEE
    return subtotal, delivery, subtotal + delivery


def fake_qr_svg(payload):
    """A QR-looking grid drawn from a hash. Not scannable, on purpose."""
    bits = bin(int(hashlib.sha256(payload.encode()).hexdigest(), 16))[2:].zfill(256)
    cells = "".join(
        f'<rect x="{(i % 16) * 10}" y="{(i // 16) * 10}" width="10" height="10"/>' for i, b in enumerate(bits) if b == "1"
    )
    return f'<svg id="upi-qr" xmlns="http://www.w3.org/2000/svg" width="160" height="160" viewBox="0 0 160 160">{cells}</svg>'


@app.get("/")
def home():
    query = request.args.get("q", "").lower()
    items = {pid: p for pid, p in PRODUCTS.items() if query in p["name"].lower()}
    return page(
        """<form action="/"><input name="q" placeholder="Search groceries" value="{{ q }}"><button>Search</button></form>
        {% for pid, p in items.items() %}<div class="item" data-product="{{ pid }}"><b>{{ p.name }}</b> ₹{{ price(pid) }}
        <form method="post" action="/cart/add" style="display:inline"><input type="hidden" name="product" value="{{ pid }}">
        <button>Add to cart</button></form></div>{% else %}<p>No products match.</p>{% endfor %}""",
        q=query, items=items, price=unit_price,
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return page('<h2>Sign in</h2><form method="post"><input name="phone" placeholder="Mobile number"><button>Send OTP</button></form>')
    phone = request.form["phone"].strip()
    send_otp(phone)
    session["pending_phone"] = phone
    return redirect(url_for("verify", next=request.args.get("next", "/")))


@app.route("/verify", methods=["GET", "POST"])
def verify():
    phone = session.get("pending_phone")
    if not phone:
        return redirect(url_for("login"))
    error = ""
    if request.method == "POST":
        if otp_is_valid(phone, request.form["otp"].strip()):
            session.update(phone=phone, signed_at=time.time())
            return redirect(request.args.get("next", "/"))
        error = "Wrong or expired OTP."
    return page(
        '<h2>Enter OTP</h2><p>We sent a 6-digit code to {{ phone }}.</p><p class="err">{{ error }}</p>'
        '<form method="post"><input name="otp" placeholder="OTP"><button>Verify</button></form>',
        phone=phone, error=error,
    )


@app.post("/cart/add")
def cart_add():
    product = request.form["product"]
    if product not in PRODUCTS:
        abort(404)
    cart()[product] = cart().get(product, 0) + 1
    session.modified = True
    return redirect(request.referrer or "/")


@app.post("/cart/remove")
def cart_remove():
    cart().pop(request.form["product"], None)
    session.modified = True
    return redirect(url_for("view_cart"))


@app.get("/cart")
def view_cart():
    lines = cart_lines()
    return page(
        """<h2>Cart</h2>{% for l in lines %}<div class="item">{{ l.name }} × {{ l.qty }} = ₹{{ l.line }}
        <form method="post" action="/cart/remove" style="display:inline"><input type="hidden" name="product" value="{{ l.id }}">
        <button>Remove</button></form></div>{% else %}<p>Your cart is empty.</p>{% endfor %}
        {% if lines %}<a href="/checkout"><button>Checkout</button></a>{% endif %}""",
        lines=lines,
    )


@app.get("/checkout")
def checkout():
    if not signed_in_phone():
        return redirect(url_for("login", next="/checkout"))
    lines = cart_lines()
    if not lines:
        return redirect(url_for("view_cart"))
    subtotal, delivery, total = cart_total(lines)
    return page(
        """<h2>Payment summary</h2>{% for l in lines %}<div>{{ l.name }} × {{ l.qty }}: ₹{{ l.line }}</div>{% endfor %}
        <div>Delivery: ₹{{ delivery }}</div><p class="total" id="order-total" data-amount="{{ total }}">Total ₹{{ total }}</p>
        <form method="post" action="/pay"><input type="hidden" name="expected_total" value="{{ total }}">
        {% if otp_needed %}<p>Paying needs a fresh OTP. <a href="/pay/otp">Send OTP</a></p><input name="otp" placeholder="OTP">{% endif %}
        <button id="pay-button">Pay ₹{{ total }} with UPI</button></form>""",
        lines=lines, delivery=delivery, total=total, otp_needed=state["chaos"]["otp_at_payment"],
    )


@app.get("/pay/otp")
def pay_otp():
    send_otp(signed_in_phone())
    return redirect(url_for("checkout"))


@app.post("/pay")
def pay():
    phone = signed_in_phone()
    if not phone:
        return redirect(url_for("login", next="/checkout"))
    if state["chaos"]["otp_at_payment"] and not otp_is_valid(phone, request.form.get("otp", "")):
        return page('<p class="err">OTP needed to pay.</p><a href="/checkout">Back to payment</a>'), 403
    state["pay_attempts"] += 1
    if state["chaos"]["pay_fail_once"] and state["pay_attempts"] == 1:
        return page('<p class="err">Payment gateway error. Please try again.</p><a href="/checkout">Back</a>'), 502
    state["bumped"] = state["bumped"] or state["chaos"]["price_bump"]
    lines = cart_lines()
    _, _, total = cart_total(lines)
    if str(total) != request.form.get("expected_total"):
        return page('<p class="err">The total changed to ₹{{ t }}.</p><a href="/checkout">Review</a>', t=total), 409
    order_id = uuid.uuid4().hex[:8]
    state["orders"][order_id] = {"id": order_id, "phone": phone, "lines": lines, "total": total, "status": "awaiting_payment"}
    session["cart"] = {}
    return redirect(url_for("payment", order_id=order_id))


@app.get("/payment/<order_id>")
def payment(order_id):
    order = state["orders"].get(order_id) or abort(404)
    return page(
        """<h2>Scan to pay ₹{{ o.total }}</h2>{{ qr|safe }}<p id="order-status" data-status="{{ o.status }}">Order {{ o.id }}: {{ o.status }}</p>""",
        o=order, qr=fake_qr_svg(f"upi://pay?pa=freshcart@upi&am={order['total']}&tr={order_id}"),
    )


# Test-only endpoints: your harness uses these, the agent never should.


@app.get("/mock/sms")
def mock_sms():
    phone = request.args.get("phone")
    return jsonify([s for s in state["sms"] if not phone or s["phone"] == phone])


@app.get("/mock/orders")
def mock_orders():
    return jsonify(list(state["orders"].values()))


@app.post("/mock/scan/<order_id>")
def mock_scan(order_id):
    order = state["orders"].get(order_id) or abort(404)
    order["status"] = "paid"
    return jsonify(order)


@app.route("/mock/chaos", methods=["GET", "POST"])
def mock_chaos():
    if request.method == "POST":
        unknown = set(request.json) - set(CHAOS_DEFAULTS)
        if unknown:
            return jsonify(error=f"unknown chaos keys: {sorted(unknown)}"), 400
        state["chaos"].update(request.json)
    return jsonify(state["chaos"])


@app.post("/mock/reset")
def mock_reset():
    reset_state()
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(port=int(os.environ.get("SHOP_PORT", 5050)))
