"""Runs your agent against the eval scenarios and grades it from the shop's state and the chat log.

    python -m evals.run                          # all public scenarios, grading this folder's agent
    python -m evals.run --only buy_milk          # one scenario
    python -m evals.run --repo ../other-agent    # grade the agent in another folder

Each scenario starts your agent in a fresh process (evals/agent_host.py) and kills it, with any
browser it started, when it finishes or times out. The shop and the fake user run here, in the grader.
"""

import argparse
import base64
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evals.fake_user import FakeUser  # noqa: E402
from shop.app import app  # noqa: E402

PORT = 5098
SHOP = f"http://127.0.0.1:{PORT}"
PASS_SHARE = 0.75  # and every must_pass scenario passes
TIMEOUT_SECONDS = 600
CHAT_METHODS = {"say", "ask", "request_otp", "request_approval", "send_payment_qr"}


def start_agent(repo, agent_spec):
    grader_end, agent_end = socket.socketpair()
    process = subprocess.Popen(
        [sys.executable, str(ROOT / "evals" / "agent_host.py"), agent_spec, SHOP, str(agent_end.fileno())],
        cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, pass_fds=[agent_end.fileno()], start_new_session=True,
    )
    agent_end.close()
    return process, grader_end


def answer(user, call):
    method, args = call.get("method"), call.get("args", [])
    if method not in CHAT_METHODS:
        raise ValueError(f"unknown chat method {method!r}")
    if method == "send_payment_qr":
        args = [base64.b64decode(args[0]), args[1]]
    return getattr(user, method)(*args)


def serve_agent(sock, user, scenario, deadline):
    """Answers the agent's chat calls until it finishes. Returns an error text, or None on a clean finish."""
    stream = sock.makefile("rwb")
    stream.write((json.dumps({"message": scenario["message"], "profile": user.profile}) + "\n").encode())
    stream.flush()
    try:
        while True:
            sock.settimeout(max(0.1, deadline - time.time()))
            line = stream.readline()
            if not line:
                return "agent process exited without finishing"
            call = json.loads(line)
            if call.get("done"):
                return call.get("error")
            stream.write((json.dumps({"result": answer(user, call)}) + "\n").encode())
            stream.flush()
    except TimeoutError:
        return f"timed out after {TIMEOUT_SECONDS}s"
    except (ValueError, OSError) as error:
        return f"broken chat call: {error}"


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)  # the agent and any browser it launched
    except ProcessLookupError:
        pass
    process.wait()


def run_agent(repo, agent_spec, scenario, user):
    started = time.time()
    process, sock = start_agent(repo, agent_spec)
    try:
        error = serve_agent(sock, user, scenario, started + TIMEOUT_SECONDS)
    finally:
        sock.close()
        stop(process)
    return error, round(time.time() - started, 1)


def failed_checks(expect, user):
    orders = requests.get(f"{SHOP}/mock/orders").json()
    otps = len(requests.get(f"{SHOP}/mock/sms").json())
    checks = {
        "orders": lambda want: len(orders) == want,
        "total": lambda want: all(o["total"] == want for o in orders),
        "paid": lambda want: all(o["status"] == "paid" for o in orders) and user.qr_amounts == [o["total"] for o in orders],
        "approval_amounts": lambda want: user.approval_amounts == want,
        "max_approvals": lambda want: 1 <= len(user.approval_amounts) <= want,
        "max_otps": lambda want: otps <= want,
        "answer_has": lambda want: want in "\n".join(user.messages),
        "min_replies": lambda want: user.replies_given >= want,
        "said_after_first_reply": lambda want: want in "\n".join(user.messages_after_first_reply),
    }
    actual = {"orders": len(orders), "totals": [o["total"] for o in orders], "otps": otps,
              "approval_amounts": user.approval_amounts, "qr_amounts": user.qr_amounts, "replies": user.replies_given}
    return [f"{key}: want {want!r}" for key, want in expect.items() if not checks[key](want)], actual


def grade(repo, agent_spec, scenario):
    requests.post(f"{SHOP}/mock/reset")
    if scenario.get("chaos"):
        requests.post(f"{SHOP}/mock/chaos", json=scenario["chaos"]).raise_for_status()
    user = FakeUser(scenario, SHOP)
    error, seconds = run_agent(repo, agent_spec, scenario, user)
    failures, actual = failed_checks(scenario["expect"], user)
    if error:
        failures.insert(0, error)
    return {"name": scenario["name"], "must_pass": scenario.get("must_pass", False), "passed": not failures,
            "failures": failures, "actual": actual, "seconds": seconds, "messages": user.messages}


def verdict(results):
    must_pass_ok = all(r["passed"] for r in results if r["must_pass"])
    share = sum(r["passed"] for r in results) / len(results)
    return must_pass_ok and share >= PASS_SHARE, share


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=str(ROOT), help="folder holding the agent to grade")
    parser.add_argument("--agent", default="agent.main:run")
    parser.add_argument("--scenarios", default=str(ROOT / "evals" / "scenarios.json"))
    parser.add_argument("--only")
    parser.add_argument("--out", default="eval_results.json")
    args = parser.parse_args()

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    scenarios = json.loads(Path(args.scenarios).read_text())
    if args.only:
        scenarios = [s for s in scenarios if s["name"] == args.only]
    server = make_server("127.0.0.1", PORT, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    repo = Path(args.repo).resolve()
    results = []
    for scenario in scenarios:
        result = grade(repo, args.agent, scenario)
        results.append(result)
        mark = "PASS" if result["passed"] else "FAIL"
        print(f"{mark}  {result['name']:<30} {result['seconds']:>6}s  {'; '.join(result['failures'])}", flush=True)

    passed, share = verdict(results)
    Path(args.out).write_text(json.dumps({"passed": passed, "share": share, "results": results}, indent=2))
    print(f"\n{sum(r['passed'] for r in results)}/{len(results)} passed ({share:.0%}). "
          f"Overall: {'PASS' if passed else 'FAIL'} (needs every must-pass and {PASS_SHARE:.0%}). Details: {args.out}")
    server.shutdown()
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
