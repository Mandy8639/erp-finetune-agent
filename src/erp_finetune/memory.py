"""Deterministic session memory with a dreaming consolidation step.

Modelled on the dreaming pattern in mini-agent-memory: session notes
accumulate per requester, and a consolidation ("dream") step merges
recurring topics into a small wiki. Everything is rule-based and
deterministic — no model call, no spend, no learned state.

The memory layer never changes a decision: the agent records each
question it is asked and dreams when a product area reaches three
notes, but the guardrail and the stub reasoner never read memory. It
is a context-engineering surface (information routing and memory),
not a decision input, and the code says so.
"""

from __future__ import annotations

from collections import Counter

from erp_finetune.retrieval import tokenize

# A topic enters the wiki only when it recurs across notes.
DREAM_MIN_NOTES = 2
# Notes per area that trigger a dream consolidation.
DREAM_TRIGGER_NOTES = 3


class SessionMemory:
    """Per-requester session notes plus a small consolidated wiki."""

    def __init__(self) -> None:
        self.notes: dict[str, list[dict]] = {}
        self.wiki: dict[str, list[dict]] = {}
        self.dreams: int = 0

    def note(self, requester_id: str, text: str, source: str, domain: str) -> dict:
        """Record one session note. Returns the note."""
        entry = {"text": text, "source": source, "domain": domain}
        self.notes.setdefault(requester_id, []).append(entry)
        return entry

    def notes_for(self, requester_id: str) -> list[dict]:
        """A copy of one requester's session notes, in order."""
        return [dict(note) for note in self.notes.get(requester_id, [])]

    def dream(self) -> list[dict]:
        """Consolidate all session notes into wiki entries.

        Topics are tokens that recur across at least ``DREAM_MIN_NOTES``
        notes in the same area, across all requesters. Re-running a
        dream is idempotent: the wiki is recomputed from the notes,
        never appended to blindly.
        """
        by_domain: dict[str, list[dict]] = {}
        for notes in self.notes.values():
            for note in notes:
                by_domain.setdefault(note["domain"], []).append(note)
        new_wiki: dict[str, list[dict]] = {}
        for domain, domain_notes in sorted(by_domain.items()):
            counts: Counter = Counter()
            sources: dict[str, list[str]] = {}
            for note in domain_notes:
                for token in set(tokenize(note["text"])):
                    counts[token] += 1
                    sources.setdefault(token, []).append(note["source"])
            entries = [
                {"topic": token, "note_count": counts[token], "sources": sorted(sources[token])}
                for token in sorted(counts)
                if counts[token] >= DREAM_MIN_NOTES
            ]
            if entries:
                new_wiki[domain] = entries
        self.wiki = new_wiki
        self.dreams += 1
        return [
            {"domain": domain, **entry}
            for domain, entries in sorted(new_wiki.items())
            for entry in entries
        ]

    def wiki_for(self) -> list[dict]:
        """The consolidated wiki, flattened, in deterministic order."""
        return [
            {"domain": domain, **entry}
            for domain, entries in sorted(self.wiki.items())
            for entry in entries
        ]

    def needs_dream(self, requester_id: str, domain: str) -> bool:
        """True when one area has reached the dream trigger."""
        count = sum(1 for note in self.notes.get(requester_id, []) if note["domain"] == domain)
        return count >= DREAM_TRIGGER_NOTES

    def summary(self) -> dict:
        """Counts only — no note text leaves the memory layer unasked."""
        return {
            "requesters": len(self.notes),
            "notes": sum(len(notes) for notes in self.notes.values()),
            "wiki_entries": sum(len(entries) for entries in self.wiki.values()),
            "dreams": self.dreams,
        }
