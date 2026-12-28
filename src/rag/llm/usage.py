"""Count the requests a provider makes and the tokens they use, so costs are measured.

A provider owns one `UsageLog`. Every attempt counts as a request (retries count against the
provider's quota too). Only attempts that came back with a token count add tokens; a successful
attempt without one is counted in `unmeasured`, and then no cost can be stated honestly.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass
class UsageLog:
    requests: int = 0  # every attempt, failed ones included
    failed: int = 0  # attempts that raised or were abandoned
    input_tokens: int = 0
    output_tokens: int = 0  # for Gemini this includes thinking tokens, which are billed as output
    unmeasured: int = 0  # successful attempts whose response carried no token count

    def record(self, input_tokens: int | None, output_tokens: int | None) -> None:
        """One successful attempt."""
        self.requests += 1
        if input_tokens is None or output_tokens is None:
            self.unmeasured += 1
            return
        self.input_tokens += max(0, input_tokens)
        self.output_tokens += max(0, output_tokens)

    def record_failure(self) -> None:
        self.requests += 1
        self.failed += 1

    def snapshot(self) -> UsageLog:
        return replace(self)

    def since(self, earlier: UsageLog) -> UsageLog:
        """What was used after `earlier` (a snapshot of this same log) was taken."""
        return UsageLog(
            requests=self.requests - earlier.requests,
            failed=self.failed - earlier.failed,
            input_tokens=self.input_tokens - earlier.input_tokens,
            output_tokens=self.output_tokens - earlier.output_tokens,
            unmeasured=self.unmeasured - earlier.unmeasured,
        )

    @property
    def measured(self) -> bool:
        """True when every successful request reported its tokens, so token totals are complete."""
        return self.unmeasured == 0 and self.requests > self.failed
