"""Session-memory tests: notes, dream trigger, consolidation, summary."""

from __future__ import annotations

from erp_finetune.memory import DREAM_TRIGGER_NOTES, SessionMemory


def test_note_and_notes_for():
    memory = SessionMemory()
    entry = memory.note("REQ-01", "What is the quote turnaround time?", "EF-001", "sales")
    assert entry["domain"] == "sales"
    assert len(memory.notes_for("REQ-01")) == 1
    assert memory.notes_for("REQ-02") == []


def test_needs_dream_triggers_at_three_notes_in_one_area():
    memory = SessionMemory()
    for i in range(DREAM_TRIGGER_NOTES - 1):
        memory.note("REQ-01", f"Question {i} about quote turnaround.", f"EF-00{i}", "sales")
    assert memory.needs_dream("REQ-01", "sales") is False
    memory.note("REQ-01", "One more question about quote turnaround.", "EF-003", "sales")
    assert memory.needs_dream("REQ-01", "sales") is True
    assert memory.needs_dream("REQ-01", "finance") is False


def test_dream_consolidates_recurring_topics_into_the_wiki():
    memory = SessionMemory()
    memory.note("REQ-01", "What is the quote turnaround time?", "EF-001", "sales")
    memory.note("REQ-01", "How fast is the quote turnaround?", "EF-002", "sales")
    memory.note("REQ-02", "What is the quote turnaround time?", "EF-003", "sales")
    entries = memory.dream()
    assert entries, "a recurring token should enter the wiki"
    quote = next(e for e in entries if e["topic"] == "quote")
    assert quote["note_count"] == 3
    assert quote["domain"] == "sales"
    assert memory.wiki_for() == entries


def test_dream_is_idempotent():
    memory = SessionMemory()
    memory.note("REQ-01", "What is the quote turnaround time?", "EF-001", "sales")
    memory.note("REQ-01", "How fast is the quote turnaround?", "EF-002", "sales")
    first = memory.dream()
    second = memory.dream()
    assert first == second
    assert memory.dreams == 2


def test_summary_counts_only():
    memory = SessionMemory()
    memory.note("REQ-01", "What is the quote turnaround time?", "EF-001", "sales")
    memory.note("REQ-02", "What is the VIX term structure?", "EF-002", "finance")
    summary = memory.summary()
    assert summary == {"requesters": 2, "notes": 2, "wiki_entries": 0, "dreams": 0}
