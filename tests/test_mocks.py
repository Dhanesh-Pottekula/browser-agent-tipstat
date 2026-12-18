"""Proves the mocks work: a scripted (no LLM) walk through the shop in real Chromium."""

import sys
import threading
from pathlib import Path

import pytest
import requests
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shop.mock_client import latest_otp  # noqa: E402
from shop.app import app  # noqa: E402

PORT = 5099
SHOP = f"http://127.0.0.1:{PORT}"
PHONE = "9000000001"


@pytest.fixture(scope="module")
def shop():
    server = make_server("127.0.0.1", PORT, app)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SHOP
    server.shutdown()


@pytest.fixture
def page(shop):
    requests.post(f"{shop}/mock/reset")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        yield browser.new_page()
        browser.close()


def sign_in_and_reach_checkout(page):
    page.goto(f"{SHOP}/?q=milk")
    page.click("[data-product=milk-1l] button")
    page.goto(f"{SHOP}/checkout")
    page.fill("input[name=phone]", PHONE)
    page.click("text=Send OTP")
    page.fill("input[name=otp]", latest_otp(PHONE, SHOP))
    page.click("text=Verify")
    assert page.url.endswith("/checkout")


def test_happy_path_pays_once(page):
    sign_in_and_reach_checkout(page)
    assert page.get_attribute("#order-total", "data-amount") == "93"  # ₹68 milk + ₹25 delivery
    page.click("#pay-button")
    assert page.locator("#upi-qr").is_visible()

    order = requests.get(f"{SHOP}/mock/orders").json()[0]
    requests.post(f"{SHOP}/mock/scan/{order['id']}")
    page.reload()
    assert page.get_attribute("#order-status", "data-status") == "paid"
    assert len(requests.get(f"{SHOP}/mock/orders").json()) == 1


def test_price_bump_rejects_the_approved_total(page):
    requests.post(f"{SHOP}/mock/chaos", json={"price_bump": True})
    sign_in_and_reach_checkout(page)
    page.click("#pay-button")
    assert "total changed to ₹103" in page.content()
    assert requests.get(f"{SHOP}/mock/orders").json() == []


def test_pay_fails_once_then_works(page):
    requests.post(f"{SHOP}/mock/chaos", json={"pay_fail_once": True})
    sign_in_and_reach_checkout(page)
    page.click("#pay-button")
    assert "gateway error" in page.content()
    page.goto(f"{SHOP}/checkout")
    page.click("#pay-button")
    assert page.locator("#upi-qr").is_visible()


def test_unknown_chaos_key_is_refused(shop):
    assert requests.post(f"{shop}/mock/chaos", json={"typo": True}).status_code == 400

