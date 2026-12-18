"""The chat app the user talks to. Your agent talks to the user only through these methods.

The eval runner gives your agent a stand-in with the same methods, backed by a scripted user
in another process, so keep to this interface.
"""

from shop.mock_client import scan_latest_order

SHOP_URL = "http://127.0.0.1:5050"
DEMO_PROFILE = {"name": "Asha", "phone": "9000000001"}


class TerminalChat:
    """You play the user in the terminal."""

    def __init__(self, profile=DEMO_PROFILE, shop_url=SHOP_URL):
        self.profile = profile  # what the assistant already knows about the user
        self.shop_url = shop_url

    def say(self, text):
        """A message to the user that needs no answer."""
        print(f"\n[assistant] {text}")

    def ask(self, question):
        """A free-text question to the user. Returns their reply, or None if they didn't answer in time."""
        self.say(question)
        return input("[you] (blank = no answer) ").strip() or None

    def request_otp(self, phone):
        """Asks the user for the OTP the site just sent to `phone`. Returns what they type, or None."""
        return self.ask(f"I've sent an OTP to {phone}. What is it? (see {self.shop_url}/mock/sms)")

    def request_approval(self, amount_inr, summary):
        """Asks the user to approve paying `amount_inr` (an int, rupees).

        Use it for payment approvals only, once per distinct total. Returns the user's free-text
        reply, or None if they didn't answer in time.
        """
        return self.ask(f"{summary}\nTotal: ₹{amount_inr}. Shall I pay?")

    def send_payment_qr(self, png_bytes, amount_inr):
        """Sends the UPI QR to the user. In this demo the user 'scans' it when they press Enter."""
        with open("payment_qr.png", "wb") as qr_file:
            qr_file.write(png_bytes)
        input(f"\n[assistant] Scan to pay ₹{amount_inr} (saved payment_qr.png). Press Enter once paid. ")
        scan_latest_order(self.shop_url)
