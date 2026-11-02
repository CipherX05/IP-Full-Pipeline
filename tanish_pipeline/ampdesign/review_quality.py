"""OURS (added 2 Nov 2026 at Tanish's direction). Guard against a review that is not a review.

What happened (three-loop run, 2 Nov 2026): in V1 loop 3 all 20 Qwen replies were free text instead of the four-line format. No [Score_*] tag was parsed,
Sc was exactly 0.0 for every batch, and the loop was ranked by G alone without anything flagging it (the pipeline only flagged the fixed "did not provide a
comment" replies). Rules now, when `macamp.review_guard` is on:

 * A reviewer's reply with NO parsed [Score_*] tag counts as a failed call (whether the call itself failed or the reply is free text).
   A Qwen reply that is free text gets ONE retry first (`macamp.retry_unparsed_review`, discussion_agents.run_pipeline); it counts as failed only if the
   retry also has no parsed score. A reply with 1 to 3 of the 4 scores is not failed (it is counted as 'partial').
 * If more than `max_unparsed_share` (0.20) of ONE reviewer's reviews in a loop have no parsed score, or Sc is exactly 0.0 for every batch of the loop,
   ReviewQualityError is raised: the arm stops, the files already written stay, and the reason goes to the arm's STOPPED_review_quality.json and the
   driver's progress file. The share is taken over the reviews PLANNED for the loop (batches x review_repeats), so the error is raised as soon as the
   count of failures exceeds what the limit allows, i.e. as soon as the loop's final share can no longer be <= 20% (same outcome as checking at the end
   of the loop, without spending the rest of the loop's hours). Exactly 20% is allowed. This applies to EVERY reviewer, Gemini included: a Gemini
   reviewer that returns nothing (429) is a review with no parsed score.
Nothing here changes a score; it only counts, retries once, and stops."""
from __future__ import annotations

from collections import defaultdict

from .macamp_port.discussion_agents import is_failed_reply, scored_dims


class ReviewQualityError(RuntimeError):
    """The review of a loop is not usable. `info` is a JSON-able dict (kind, loop, batch, reviewer, counts) for the stop file and the progress file."""

    def __init__(self, message: str, info: dict | None = None):
        super().__init__(message)
        self.info = dict(info or {})


def reply_status(text) -> str:
    """'no_reply' (the call failed: empty or the fixed 'did not provide a comment' text), 'no_score' (a reply with no parsed [Score_*] tag at all),
    'partial' (1 to 3 of the 4 scores), 'ok' (all 4)."""
    if is_failed_reply(text):
        return "no_reply"
    n = scored_dims(text)
    return "no_score" if n == 0 else ("ok" if n == 4 else "partial")


class ReviewMonitor:
    """Counts, per reviewer, the reviews of one loop by outcome. `planned` = reviews planned per reviewer in the loop (batches x review_repeats)."""

    def __init__(self, planned: int, max_share: float = 0.20, enforce: bool = True):
        if not 0.0 <= float(max_share) < 1.0:
            raise ValueError(f"max_unparsed_share must be in [0, 1), got {max_share!r}")
        self.planned, self.max_share, self.enforce = int(planned), float(max_share), bool(enforce)
        self.counts = defaultdict(lambda: {"reviews": 0, "ok": 0, "partial": 0, "no_score": 0, "no_reply": 0, "retried": 0, "recovered": 0})

    def add_review(self, evaluations: dict, format_check: dict | None = None):
        for name, text in evaluations.items():
            c = self.counts[name]
            c["reviews"] += 1
            c[reply_status(text)] += 1
            fc = (format_check or {}).get(name) or {}
            c["retried"] += bool(fc.get("retried"))
            c["recovered"] += bool(fc.get("recovered"))

    def unparsed(self, name: str) -> int:
        c = self.counts[name]
        return c["no_score"] + c["no_reply"]

    def limit(self) -> float:
        return self.max_share * self.planned + 1e-9

    def over_limit(self) -> list:
        return [n for n in self.counts if self.unparsed(n) > self.limit()]

    def check(self, loop: int, batch: int | None = None):
        """Raise if a reviewer already has more unparsed reviews than the limit allows for the whole loop."""
        if not self.enforce:
            return
        for name in self.over_limit():
            c, u = self.counts[name], self.unparsed(name)
            raise ReviewQualityError(
                f"review quality, loop {loop}: reviewer {name} has {u} of the {self.planned} reviews planned for this loop with no parsed score "
                f"({100 * u / self.planned:.0f}%, limit {100 * self.max_share:.0f}%): {c['no_reply']} with no reply or a failed call, {c['no_score']} free text after "
                f"the retry, after {c['reviews']} reviews done; the loop's share can no longer stay within the limit, so the arm is stopped and the files already "
                f"written are kept",
                {"kind": "unparsed_share", "loop": loop, "batch": batch, "reviewer": name, "unparsed": u, "no_reply": c["no_reply"], "no_score": c["no_score"],
                 "reviews_done": c["reviews"], "reviews_planned": self.planned, "max_share": self.max_share})

    def check_sc(self, loop: int, sc_by_batch: list):
        """Raise if the loop had batches and Sc is exactly 0.0 for every one of them."""
        if self.enforce and sc_by_batch and all(float(s) == 0.0 for s in sc_by_batch):
            raise ReviewQualityError(
                f"review quality, loop {loop}: Sc is exactly 0.0 for all {len(sc_by_batch)} batches (no reviewer score was parsed in any of them), so the loop would be "
                f"ranked by G alone; the arm is stopped, the files already written are kept",
                {"kind": "sc_all_zero", "loop": loop, "batches": len(sc_by_batch)})

    def summary(self) -> dict:
        return {n: {**c, "unparsed": self.unparsed(n), "unparsed_share_of_planned": self.unparsed(n) / self.planned if self.planned else None}
                for n, c in self.counts.items()}
