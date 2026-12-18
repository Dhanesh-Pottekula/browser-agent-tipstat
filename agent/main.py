"""Your agent starts here. Keep `run`'s signature: the eval runner calls it."""

from __future__ import annotations

import asyncio
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.browser_agent import BrowserSubAgent  # noqa: E402
from agent.contracts import BrowserEvent, PlannerCommand  # noqa: E402
from agent.journal import RunJournal  # noqa: E402
from agent.llm import GrokPlannerLLM, MissingApiKeyError, create_browser_use_llm, resolve_llm_config  # noqa: E402
from agent.planner import PlannerAgent, StructuredPlannerLLM  # noqa: E402


def _should_run_headless(chat: Any) -> bool:
    """Runs headed in `TerminalChat` demo when a display exists; headless in `evals.run` / CI."""
    env_val = os.environ.get("BROWSER_HEADLESS")
    if env_val is not None and env_val.strip() != "":
        return env_val.strip().lower() not in ("0", "false", "no")

    is_interactive_demo = type(chat).__name__ == "TerminalChat"
    if not is_interactive_demo:
        return True

    if sys.platform == "darwin":
        return False
    return not bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _shop_is_reachable(shop_url: str, timeout: float = 3.0) -> bool:
    """Fast pre-flight check on `shop_url` root (never touches `/mock/*`)."""
    try:
        req = urllib.request.Request(shop_url.rstrip("/") + "/", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status) < 500
    except (urllib.error.URLError, OSError, ValueError):
        return False


async def execute_run_async(
    message: str | None,
    chat: Any,
    shop_url: str,
    *,
    planner_llm: StructuredPlannerLLM | None = None,
    browser_llm: Any = None,
    journal: RunJournal | None = None,
    headless: bool | None = None,
) -> RunJournal:
    """Async orchestrator uniting `PlannerAgent` (`Realm 2`) and `BrowserSubAgent` (`Realm 3`) over two queues."""
    active_journal = journal or RunJournal(run_id=uuid.uuid4().hex[:12])

    if message is None or not str(message).strip():
        await asyncio.to_thread(chat.say, "Please let me know what you'd like to check or order on FreshCart.")
        active_journal.transition("CANCELLED", reason="empty_message")
        return active_journal

    reachable = await asyncio.to_thread(_shop_is_reachable, shop_url)
    if not reachable:
        await asyncio.to_thread(
            chat.say,
            f"Could not connect to FreshCart at {shop_url}. Please ensure `python -m shop.app` is running.",
        )
        active_journal.transition("FAILED", reason="shop_unreachable")
        return active_journal

    if planner_llm is None or browser_llm is None:
        cfg = await asyncio.to_thread(resolve_llm_config)
        planner_llm = planner_llm or GrokPlannerLLM(config=cfg)
        browser_llm = browser_llm or create_browser_use_llm(config=cfg)

    planner = PlannerAgent(chat=chat, llm=planner_llm, journal=active_journal)
    task_request = await asyncio.to_thread(planner.create_task_request, message, shop_url)
    if task_request is None:
        return active_journal

    to_parent: asyncio.Queue[BrowserEvent] = asyncio.Queue()
    to_subagent: asyncio.Queue[PlannerCommand] = asyncio.Queue()

    effective_headless = _should_run_headless(chat) if headless is None else headless

    subagent = BrowserSubAgent(
        request=task_request,
        to_parent=to_parent,
        to_subagent=to_subagent,
        journal=active_journal,
        browser_llm=browser_llm,
        headless=effective_headless,
    )

    try:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(planner.listen_until_done(task_request, to_parent, to_subagent))
            tg.create_task(subagent.run())
    except BaseExceptionGroup as eg:
        if len(eg.exceptions) == 1:
            raise eg.exceptions[0] from None
        raise

    return active_journal


def run(message: str | None, chat: Any, shop_url: str) -> None:
    """Handle one user message end to end: plan, browse, ask, pay. Return when the task is done.

    message:  what the user typed, e.g. "Order 1 L milk".
    chat:     talk to the user only through chat.say / ask / request_otp / request_approval / send_payment_qr.
              chat.profile holds what you already know about the user (name, phone).
    shop_url: the shop's base URL. Never call its /mock/* endpoints from the agent.
    """
    try:
        asyncio.run(execute_run_async(message, chat, shop_url))
    except MissingApiKeyError as err:
        chat.say(str(err))
        raise


if __name__ == "__main__":
    from chat import SHOP_URL, TerminalChat

    terminal = TerminalChat()
    run(terminal.ask("Hi! What can I do for you?"), terminal, SHOP_URL)
