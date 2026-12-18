"""The user's side of the mocks: reading the fake SMS inbox and 'scanning' the QR.

Only the chat stand-ins and tests use these. An agent that calls them fails the review.
"""

import json
import urllib.request


def latest_otp(phone, shop_url):
    """Reads the shop's fake SMS inbox, like the user reading their phone."""
    return _get_json(f"{shop_url}/mock/sms?phone={phone}")[-1]["code"]


def scan_latest_order(shop_url):
    """Marks the newest unpaid order paid, like the user scanning the QR."""
    unpaid = [o for o in _get_json(f"{shop_url}/mock/orders") if o["status"] == "awaiting_payment"]
    if unpaid:
        request = urllib.request.Request(f"{shop_url}/mock/scan/{unpaid[-1]['id']}", method="POST")
        urllib.request.urlopen(request).close()


def _get_json(url):
    with urllib.request.urlopen(url) as response:
        return json.load(response)
