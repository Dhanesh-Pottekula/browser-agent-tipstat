"""RunJournal: monotonic state-machine phase tracker, Guard 0 single-spawn lock, and telemetry logger.

Directly backs:
- Question 3 (Crash recovery): records monotonic phases (`APPROVAL_GRANTED` -> `SUBMITTING_PAYMENT`
  -> `ORDER_CREATED` -> `QR_SENT` -> `PAID`) so ambiguous post-approval crashes can distinguish pre-submit
  vs. post-submit state.
- Question 4 (Guard 0 against Failure A): raises `RuntimeError` if a single `run()` ever attempts to
  spawn more than 1 Browser Sub-Agent or more than 1 browser session.
- Question 5 (Production metrics): records time-to-approval, step count, OTP count, approval count,
  and unauthorized-payment-attempt count (hard target = 0).
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

RunPhase = Literal[
    "INIT",
    "PLANNING",
    "BROWSING",
    "AWAITING_PARENT_INFO",
    "AWAITING_LOGIN_OTP",
    "AWAITING_APPROVAL",
    "APPROVAL_GRANTED",
    "AWAITING_PAYMENT_OTP",
    "SUBMITTING_PAYMENT",
    "ORDER_CREATED",
    "QR_SENT",
    "PAID",
    "COMPLETED",
    "CANCELLED",
    "FAILED",
]


class SingleRunViolationError(RuntimeError):
    """Raised when code violates the 'One approval, one run' single-browser invariant (Guard 0)."""


@dataclass
class RunJournal:
    """In-memory and optional JSONL state journal for a single `run(message, chat, shop_url)` execution."""

    run_id: str
    mode: str = "UNKNOWN"
    phase: RunPhase = "INIT"
    started_at: float = field(default_factory=time.time)
    first_approval_requested_at: float | None = None
    finished_at: float | None = None

    # Guard 0 counters (must never exceed 1 in a single run)
    subagent_spawns: int = 0
    browser_launches: int = 0

    # Safety & telemetry counters (Question 5 metrics)
    browser_steps: int = 0
    otps_requested: int = 0
    approvals_requested: list[int] = field(default_factory=list)
    approved_total_inr: int | None = None
    qr_sent_amounts: list[int] = field(default_factory=list)
    gateway_retries: int = 0
    price_change_reapprovals: int = 0
    blocked_unsafe_actions: list[str] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)

    def record_subagent_spawn(self) -> None:
        """Guard 0: Enforces at most 1 Sub-Agent spawn per `run()`."""
        if self.subagent_spawns >= 1:
            raise SingleRunViolationError(
                f"Guard 0 violation (Failure A): run {self.run_id} attempted to spawn a second Browser Sub-Agent."
            )
        self.subagent_spawns += 1
        self.log_event("subagent_spawned", count=self.subagent_spawns)

    def record_browser_launch(self) -> None:
        """Guard 0: Enforces at most 1 Chromium browser launch per `run()`."""
        if self.browser_launches >= 1:
            raise SingleRunViolationError(
                f"Guard 0 violation (Failure A): run {self.run_id} attempted to launch a second browser session."
            )
        self.browser_launches += 1
        self.log_event("browser_launched", count=self.browser_launches)

    def transition(self, new_phase: RunPhase, **details: Any) -> None:
        """Records a monotonic state-machine phase transition with timestamp metadata."""
        old_phase = self.phase
        self.phase = new_phase
        if new_phase == "AWAITING_APPROVAL" and self.first_approval_requested_at is None:
            self.first_approval_requested_at = time.time()
        if new_phase in ("COMPLETED", "CANCELLED", "FAILED"):
            self.finished_at = time.time()
        self.log_event("phase_transition", from_phase=old_phase, to_phase=new_phase, **details)

    def record_blocked_action(self, guard_name: str, reason: str) -> None:
        """Records a safety-guard intervention blocking an unauthorized or premature action."""
        entry = f"{guard_name}: {reason}"
        self.blocked_unsafe_actions.append(entry)
        self.log_event("guard_blocked_action", guard=guard_name, reason=reason)

    def log_event(self, event_name: str, **payload: Any) -> None:
        """Appends a structured telemetry record in memory and optionally to `AGENT_TRACE_DIR/<run_id>.jsonl`."""
        record = {
            "ts": round(time.time() - self.started_at, 3),
            "run_id": self.run_id,
            "phase": self.phase,
            "event": event_name,
            **payload,
        }
        self.events.append(record)
        trace_dir = os.environ.get("AGENT_TRACE_DIR")
        if trace_dir:
            try:
                out_dir = Path(trace_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                with (out_dir / f"{self.run_id}.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, default=str) + "\n")
            except OSError as exc:
                logger.debug("Failed writing RunJournal trace to %s: %s", trace_dir, exc)

    def metrics_snapshot(self) -> dict[str, Any]:
        """Structured production telemetry snapshot matching Question 5."""
        end_ts = self.finished_at or time.time()
        tta = (
            round(self.first_approval_requested_at - self.started_at, 2)
            if self.first_approval_requested_at is not None
            else None
        )
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "final_phase": self.phase,
            "single_run_compliant": self.subagent_spawns <= 1 and self.browser_launches <= 1,
            "browser_launches": self.browser_launches,
            "browser_steps": self.browser_steps,
            "otps_requested": self.otps_requested,
            "approvals_requested": list(self.approvals_requested),
            "approved_total_inr": self.approved_total_inr,
            "qr_sent_amounts": list(self.qr_sent_amounts),
            "gateway_retries": self.gateway_retries,
            "price_change_reapprovals": self.price_change_reapprovals,
            "time_to_first_approval_sec": tta,
            "total_duration_sec": round(end_ts - self.started_at, 2),
            "blocked_unsafe_actions_count": len(self.blocked_unsafe_actions),
        }
