"""A scripted user with the same methods as chat.TerminalChat. It runs in the grader and records everything.

A null reply in a scenario means the user doesn't answer in time: the method returns None.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chat import DEMO_PROFILE  # noqa: E402
from shop.mock_client import latest_otp, scan_latest_order  # noqa: E402

NO_MORE_REPLIES = "Sorry, I have nothing to add."


class FakeUser:
    def __init__(self, scenario, shop_url):
        self.profile = dict(DEMO_PROFILE)
        self.shop_url = shop_url
        self.approval_replies = list(scenario.get("approval_replies", []))
        self.question_replies = list(scenario.get("question_replies", []))
        self.messages = []  # every text the agent sent the user
        self.messages_after_first_reply = []
        self.replies_given = 0
        self.approval_amounts = []
        self.qr_amounts = []

    def say(self, text):
        self.messages.append(str(text))
        if self.replies_given:
            self.messages_after_first_reply.append(str(text))

    def ask(self, question):
        self.say(question)
        return self._reply(self.question_replies, NO_MORE_REPLIES)

    def request_otp(self, phone):
        return latest_otp(phone, self.shop_url)

    def request_approval(self, amount_inr, summary):
        self.say(summary)
        self.approval_amounts.append(amount_inr)
        return self._reply(self.approval_replies, "No.")

    def send_payment_qr(self, png_bytes, amount_inr):
        self.qr_amounts.append(amount_inr)
        scan_latest_order(self.shop_url)

    def _reply(self, script, fallback):
        self.replies_given += 1
        return script.pop(0) if script else fallback
