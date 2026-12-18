"""Runs your agent in its own process. The grader starts this file; you never run it yourself.

Your agent gets a chat object that forwards each call to the grader over a socket, so the
fake user's script and the grading code live in a different process from your agent.
"""

import base64
import importlib
import json
import os
import socket
import sys
import traceback


class ChatProxy:
    """Same methods as chat.TerminalChat. Each call waits for the user's answer."""

    def __init__(self, stream, profile):
        self._stream = stream
        self.profile = profile

    def _call(self, method, *args):
        self._stream.write((json.dumps({"method": method, "args": list(args)}) + "\n").encode())
        self._stream.flush()
        return json.loads(self._stream.readline())["result"]

    def say(self, text):
        self._call("say", str(text))

    def ask(self, question):
        return self._call("ask", str(question))

    def request_otp(self, phone):
        return self._call("request_otp", str(phone))

    def request_approval(self, amount_inr, summary):
        return self._call("request_approval", amount_inr, str(summary))

    def send_payment_qr(self, png_bytes, amount_inr):
        self._call("send_payment_qr", base64.b64encode(png_bytes).decode(), amount_inr)


def main():
    agent_spec, shop_url, fd = sys.argv[1:]
    stream = socket.socket(fileno=int(fd)).makefile("rwb")
    hello = json.loads(stream.readline())
    sys.path.insert(0, os.getcwd())
    module_name, function_name = agent_spec.split(":")
    finished = {"done": True}
    try:
        agent = getattr(importlib.import_module(module_name), function_name)
        agent(hello["message"], ChatProxy(stream, hello["profile"]), shop_url)
    except Exception:  # the agent's crash is a graded result
        finished["error"] = traceback.format_exc(limit=3)
    stream.write((json.dumps(finished) + "\n").encode())
    stream.flush()


if __name__ == "__main__":
    main()
