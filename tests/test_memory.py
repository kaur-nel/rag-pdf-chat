import pytest

from rag.config import load_config
from rag.memory import ConversationMemory, build_memory


def test_new_memory_is_empty():
    mem = ConversationMemory(6, 500)
    assert len(mem) == 0
    assert mem.turns() == []


def test_turns_come_back_oldest_first():
    mem = ConversationMemory(6, 500)
    mem.add("q1", "a1")
    mem.add("q2", "a2")
    assert [(t.question, t.answer) for t in mem.turns()] == [("q1", "a1"), ("q2", "a2")]


def test_only_the_last_max_turns_are_kept():
    mem = ConversationMemory(6, 500)
    for i in range(8):
        mem.add(f"q{i}", f"a{i}")
    assert len(mem) == 6
    assert [t.question for t in mem.turns()] == [f"q{i}" for i in range(2, 8)]


def test_long_answer_is_cut_with_a_marker():
    mem = ConversationMemory(6, 50)
    mem.add("q", "x" * 200)
    cut = mem.turns()[0].answer
    assert len(cut) == 50
    assert cut.endswith("\u2026")


def test_answer_at_the_limit_is_unchanged():
    mem = ConversationMemory(6, 50)
    mem.add("q", "y" * 50)
    assert mem.turns()[0].answer == "y" * 50


def test_clear_forgets_everything():
    mem = ConversationMemory(6, 500)
    mem.add("q", "a")
    mem.clear()
    assert len(mem) == 0
    assert mem.turns() == []


def test_empty_question_is_rejected_and_not_stored():
    mem = ConversationMemory(6, 500)
    with pytest.raises(ValueError, match="question"):
        mem.add("   ", "a")
    assert len(mem) == 0


def test_empty_answer_is_rejected_and_not_stored():
    mem = ConversationMemory(6, 500)
    with pytest.raises(ValueError, match="answer"):
        mem.add("q", "\n ")
    assert len(mem) == 0


def test_surrounding_whitespace_is_stripped():
    mem = ConversationMemory(6, 500)
    mem.add("  q  ", "\na\n")
    assert (mem.turns()[0].question, mem.turns()[0].answer) == ("q", "a")


def test_changing_the_returned_list_does_not_change_memory():
    mem = ConversationMemory(6, 500)
    mem.add("q", "a")
    mem.turns().clear()
    assert len(mem) == 1


@pytest.mark.parametrize("turns,chars", [(0, 500), (-1, 500), (6, 1), (6, 0)])
def test_bad_limits_are_rejected(turns, chars):
    with pytest.raises(ValueError):
        ConversationMemory(turns, chars)


def test_build_memory_uses_the_config_values():
    cfg = load_config()
    mem = build_memory(cfg)
    for i in range(cfg.memory.max_turns + 3):
        mem.add(f"q{i}", "a")
    assert len(mem) == cfg.memory.max_turns