"""A dspy.LM that paces calls, waits out rate limits, and records calls that still fail.

Free Edition endpoints enforce workspace limits on requests per second and on output tokens per minute. In the
first optimization attempts (20B solver) LiteLLM's short retries ran out about 165 times; GEPA catches such exceptions and
scores the example as wrong (`failure_score`), so infrastructure failures silently distorted candidate scores.

This wrapper:
- starts calls to the same endpoint at least `min_interval_s` apart (shared across copies of the LM);
- retries transient errors (429, 5xx, timeouts, connection errors) after `wait_s`, `2*wait_s`, ... capped at
  `max_wait_s`; LiteLLM's own retries should be off (`num_retries=0`) so attempts are counted once;
- records every call that still fails in `FAILURES` (module level, so it survives DSPy/GEPA deep copies).
  A GEPA run with any recorded failure is invalid: the notebook checks `FAILURES` after compile and stops.
"""

import threading
import time

import dspy
import litellm

TRANSIENT = (litellm.RateLimitError, litellm.InternalServerError, litellm.ServiceUnavailableError,
             litellm.APIConnectionError, litellm.Timeout)

FAILURES: list[dict] = []          # calls that failed after all retries (any error type)
STATS: dict[str, dict] = {}         # per model: calls, retries by error type, wait seconds
_last_start: dict[str, float] = {}
_lock = threading.Lock()


def _stats(model: str) -> dict:
    return STATS.setdefault(model, {"calls": 0, "retries": {}, "wait_seconds": 0.0, "failures": 0})


class PatientLM(dspy.LM):
    def __init__(self, *args, rate_limit_retries: int = 8, wait_s: float = 15.0, max_wait_s: float = 120.0,
                 min_interval_s: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.rate_limit_retries = rate_limit_retries
        self.wait_s = wait_s
        self.max_wait_s = max_wait_s
        self.min_interval_s = min_interval_s

    def _pace(self):
        with _lock:
            now = time.monotonic()
            start = max(now, _last_start.get(self.model, 0.0) + self.min_interval_s)
            _last_start[self.model] = start
        if start > now:
            time.sleep(start - now)

    def forward(self, *args, **kwargs):
        stats = _stats(self.model)
        for attempt in range(self.rate_limit_retries + 1):
            self._pace()
            stats["calls"] += 1
            try:
                return super().forward(*args, **kwargs)
            except TRANSIENT as exc:
                if attempt == self.rate_limit_retries:
                    self._record_failure(exc, attempt + 1)
                    raise
                wait = min(self.wait_s * 2 ** attempt, self.max_wait_s)
                name = type(exc).__name__
                stats["retries"][name] = stats["retries"].get(name, 0) + 1
                stats["wait_seconds"] += wait
                time.sleep(wait)
            except Exception as exc:
                self._record_failure(exc, attempt + 1)
                raise

    def _record_failure(self, exc: Exception, attempts: int):
        _stats(self.model)["failures"] += 1
        FAILURES.append({"model": self.model, "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                         "attempts": attempts, "at": time.time()})


def reset():
    FAILURES.clear()
    STATS.clear()
    _last_start.clear()


def self_test():
    """No network: a transient 429 followed by success returns the answer and records no failure;
    repeated 429s raise and record a failure; a non-transient error is recorded without retrying."""
    reset()
    calls = {"n": 0}
    original = dspy.LM.forward

    def rate_limit():
        return litellm.RateLimitError("simulated 429", llm_provider="databricks", model="test")

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise rate_limit()
        return "ok"

    def always_429(self, *a, **k):
        raise rate_limit()

    def bad_request(self, *a, **k):
        raise ValueError("simulated permanent error")

    lm = PatientLM("databricks/test", rate_limit_retries=2, wait_s=0.01, max_wait_s=0.01, num_retries=0)
    try:
        dspy.LM.forward = flaky
        assert lm.forward() == "ok" and not FAILURES, "transient 429 was not recovered"
        dspy.LM.forward = always_429
        try:
            lm.forward()
            raise AssertionError("exhausted retries did not raise")
        except litellm.RateLimitError:
            pass
        assert len(FAILURES) == 1 and FAILURES[0]["attempts"] == 3, FAILURES
        dspy.LM.forward = bad_request
        try:
            lm.forward()
            raise AssertionError("permanent error did not raise")
        except ValueError:
            pass
        assert len(FAILURES) == 2 and FAILURES[1]["attempts"] == 1, FAILURES
    finally:
        dspy.LM.forward = original
        reset()
    return "PatientLM self-test passed"
