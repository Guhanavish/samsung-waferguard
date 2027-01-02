"""Production decorators: @circuit_breaker, @immutable_audit_log, @timed (PRD Section 6.5)."""

from __future__ import annotations

import functools
import inspect
import threading
import time
from collections.abc import Callable
from typing import Any, Literal, ParamSpec, TypeVar, cast

from waferguard.core.audit import HashChainAuditLog, digest_object
from waferguard.core.logging import get_case_id, get_logger

logger = get_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")
BreakerState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


class CircuitOpenError(RuntimeError):
    """Raised immediately when a ``@circuit_breaker`` is in the ``OPEN`` state."""


class _CircuitBreakerController:
    """Thread-safe CLOSED -> OPEN -> HALF_OPEN state machine."""

    def __init__(self, failure_threshold: int = 3, recovery_s: float = 30.0) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_s = float(recovery_s)
        self._lock = threading.Lock()
        self._state: BreakerState = "CLOSED"
        self._failures = 0
        self._opened_at = 0.0

    @property
    def state(self) -> BreakerState:
        """Return current circuit state, transitioning OPEN -> HALF_OPEN after recovery_s."""
        with self._lock:
            if self._state == "OPEN" and (time.monotonic() - self._opened_at) >= self.recovery_s:
                self._state = "HALF_OPEN"
            return self._state

    def before_call(self) -> None:
        """Gate execution; raises ``CircuitOpenError`` when OPEN."""
        if self.state == "OPEN":
            raise CircuitOpenError("Circuit breaker is OPEN; failing fast.")

    def on_success(self) -> None:
        """Reset failure count and close circuit on successful trial/call."""
        with self._lock:
            self._failures = 0
            self._state = "CLOSED"

    def on_failure(self) -> None:
        """Increment failure count and open circuit once threshold is reached."""
        with self._lock:
            self._failures += 1
            if self._state == "HALF_OPEN" or self._failures >= self.failure_threshold:
                self._state = "OPEN"
                self._opened_at = time.monotonic()

    def reset(self) -> None:
        """Reset breaker back to CLOSED."""
        with self._lock:
            self._failures = 0
            self._state = "CLOSED"
            self._opened_at = 0.0


def circuit_breaker(
    failure_threshold: int = 3,
    recovery_s: float = 30.0,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Protect sync or async functions with a CLOSED -> OPEN -> HALF_OPEN circuit breaker."""
    ctrl = _CircuitBreakerController(failure_threshold=failure_threshold, recovery_s=recovery_s)

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                ctrl.before_call()
                try:
                    result = await fn(*args, **kwargs)
                except Exception:
                    ctrl.on_failure()
                    raise
                ctrl.on_success()
                return result

            setattr(async_wrapper, "breaker", ctrl)
            return cast(Callable[P, R], async_wrapper)

        @functools.wraps(fn)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            ctrl.before_call()
            try:
                result = fn(*args, **kwargs)
            except Exception:
                ctrl.on_failure()
                raise
            ctrl.on_success()
            return result

        setattr(sync_wrapper, "breaker", ctrl)
        return sync_wrapper

    return decorator


_DEFAULT_AUDIT_LOG = HashChainAuditLog()


def get_default_audit_log() -> HashChainAuditLog:
    """Return process-wide default ``HashChainAuditLog``."""
    return _DEFAULT_AUDIT_LOG


def _extract_audit_log(
    args: tuple[Any, ...], override: HashChainAuditLog | None
) -> HashChainAuditLog:
    """Resolve explicit audit log, ``self.audit_log`` attribute, or default global log."""
    if override is not None:
        return override
    if args and hasattr(args[0], "audit_log"):
        cand = getattr(args[0], "audit_log")
        if isinstance(cand, HashChainAuditLog):
            return cand
    return _DEFAULT_AUDIT_LOG


def immutable_audit_log(
    event: str = "tool_call",
    audit_log: HashChainAuditLog | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Log every call's inputs, output digest, duration, and SHA-256 chain hash (Sec 6.5)."""

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                t0 = time.perf_counter()
                out = await fn(*args, **kwargs)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                log = _extract_audit_log(args, audit_log)
                cid = str(kwargs.get("case_id") or get_case_id() or "SYSTEM")
                safe_args = args[1:] if args and hasattr(args[0], "__dict__") else args
                log.append(
                    event=event,
                    case_id=cid,
                    function=fn.__qualname__,
                    inputs={
                        "args": [repr(a)[:120] for a in safe_args],
                        "kwargs": {k: repr(v)[:120] for k, v in kwargs.items()},
                    },
                    output_digest=digest_object(repr(out)[:500]),
                    duration_ms=dt_ms,
                )
                return out

            return cast(Callable[P, R], async_wrapper)

        @functools.wraps(fn)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            log = _extract_audit_log(args, audit_log)
            cid = str(kwargs.get("case_id") or get_case_id() or "SYSTEM")
            safe_args = args[1:] if args and hasattr(args[0], "__dict__") else args
            log.append(
                event=event,
                case_id=cid,
                function=fn.__qualname__,
                inputs={
                    "args": [repr(a)[:120] for a in safe_args],
                    "kwargs": {k: repr(v)[:120] for k, v in kwargs.items()},
                },
                output_digest=digest_object(repr(out)[:500]),
                duration_ms=dt_ms,
            )
            return out

        return sync_wrapper

    return decorator


def timed(budget_ms: float = 400.0) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Record latency histogram on ``wrapper.latencies_ms`` and warn if ``> budget_ms``."""
    hist: list[float] = []

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                t0 = time.perf_counter()
                try:
                    return await fn(*args, **kwargs)
                finally:
                    dt = (time.perf_counter() - t0) * 1000.0
                    hist.append(round(dt, 3))
                    if dt > budget_ms:
                        logger.warning(
                            "SLA budget exceeded for %s: %.2f ms > %.1f ms",
                            fn.__qualname__,
                            dt,
                            budget_ms,
                        )

            setattr(async_wrapper, "latencies_ms", hist)
            return cast(Callable[P, R], async_wrapper)

        @functools.wraps(fn)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                dt = (time.perf_counter() - t0) * 1000.0
                hist.append(round(dt, 3))
                if dt > budget_ms:
                    logger.warning(
                        "SLA budget exceeded for %s: %.2f ms > %.1f ms",
                        fn.__qualname__,
                        dt,
                        budget_ms,
                    )

        setattr(sync_wrapper, "latencies_ms", hist)
        return sync_wrapper

    return decorator
