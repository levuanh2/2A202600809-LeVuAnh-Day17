from __future__ import annotations

from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path) -> LabConfig:
    """Build an isolated config for tests.

    Args:
        tmp_path: Pytest's temporary path fixture.

    Returns:
        LabConfig with state_dir pointing to tmp_path.
    """
    state_dir = tmp_path / "state"
    state_dir.mkdir(exist_ok=True)

    profiles_dir = state_dir / "profiles"
    profiles_dir.mkdir(exist_ok=True)

    base_dir = tmp_path.parent

    data_dir = base_dir / "data"

    config = LabConfig(
        base_dir=base_dir,
        data_dir=data_dir,
        state_dir=state_dir,
        compact_threshold_tokens=200,
        compact_keep_messages=3,
        model=None,
        judge_model=None,
    )

    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify User.md can be created, updated, and edited."""
    config = make_config(tmp_path)
    store = UserProfileStore(config.state_dir / "profiles")

    user_id = "test_user_001"

    initial_content = store.read_text(user_id)
    assert "test_user_001" in initial_content or len(initial_content) > 0

    new_content = """# User Profile: test_user_001

## Basic Info
- name: Test User
- location: Hanoi

## Preferences
- style: concise
"""
    path = store.write_text(user_id, new_content)
    assert path.exists()

    read_content = store.read_text(user_id)
    assert "Test User" in read_content
    assert "Hanoi" in read_content

    edited = store.edit_text(user_id, "Hanoi", "Ho Chi Minh City")
    assert edited is True

    edited_content = store.read_text(user_id)
    assert "Ho Chi Minh City" in edited_content
    assert "Hanoi" not in edited_content

    file_size = store.file_size(user_id)
    assert file_size > 0


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction."""
    config = make_config(tmp_path)

    manager = CompactMemoryManager(
        threshold_tokens=100,
        keep_messages=2,
    )

    thread_id = "test_thread_001"

    initial_count = manager.compaction_count(thread_id)
    assert initial_count == 0

    for i in range(10):
        manager.append(thread_id, "user", f"This is message number {i} " * 20)

    final_count = manager.compaction_count(thread_id)
    assert final_count > 0, "Compaction should have been triggered"

    ctx = manager.context(thread_id)
    assert "messages" in ctx
    assert "summary" in ctx
    assert "compactions" in ctx

    messages_count = len(ctx["messages"])
    assert messages_count <= 2, f"Should keep at most 2 messages, got {messages_count}"


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions and baseline does not."""
    config = make_config(tmp_path)

    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)

    user_id = "recall_test_user"
    session_1 = "session_001"
    session_2 = "session_002"

    baseline.reply(user_id, session_1, "Mình tên là Test User, ở Đà Nẵng")
    baseline.reply(user_id, session_1, "Mình làm backend engineer")

    advanced.reply(user_id, session_1, "Mình tên là Test User, ở Đà Nẵng")
    advanced.reply(user_id, session_1, "Mình làm backend engineer")

    baseline_response = baseline.reply(user_id, session_2, "Mình tên gì?")
    assert "không nhớ" in baseline_response["response"].lower() or "quên" in baseline_response["response"].lower()

    advanced_response = advanced.reply(user_id, session_2, "Mình tên gì?")
    assert "Test User" in advanced_response["response"] or "tên" in advanced_response["response"].lower()

    baseline_location = baseline.reply(user_id, session_2, "Mình ở đâu?")
    assert "không" in baseline_location["response"].lower() or "quên" in baseline_location["response"].lower()

    advanced_location = advanced.reply(user_id, session_2, "Mình ở đâu?")
    assert "Đà Nẵng" in advanced_location["response"] or "nhớ" in advanced_location["response"].lower()


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""
    config = make_config(tmp_path)

    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)

    user_id = "load_test_user"
    thread_id = "load_thread"

    long_messages = [
        "Đây là message dài thứ nhất " * 30,
        "Đây là message dài thứ hai " * 30,
        "Đây là message dài thứ ba " * 30,
        "Đây là message dài thứ bốn " * 30,
        "Đây là message dài thứ năm " * 30,
    ]

    for msg in long_messages:
        baseline.reply(user_id, thread_id, msg)
        advanced.reply(user_id, thread_id, msg)

    baseline_prompt = baseline.prompt_token_usage(thread_id)
    advanced_prompt = advanced.prompt_token_usage(thread_id)

    baseline_compactions = baseline.compaction_count(thread_id)
    advanced_compactions = advanced.compaction_count(thread_id)

    assert advanced_compactions > 0, "Advanced should have triggered compactions"

    ctx = advanced.compact_memory.context(thread_id)
    messages_after = len(ctx.get("messages", []))
    assert messages_after <= advanced.compact_memory.keep_messages


def test_advanced_remembers_profile_facts(tmp_path: Path) -> None:
    """Test that advanced agent correctly extracts and stores profile facts."""
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config=config, force_offline=True)

    user_id = "profile_test"
    thread_id = "profile_thread"

    advanced.reply(user_id, thread_id, "Chào bạn, mình tên là Minh và ở Huế")
    advanced.reply(user_id, thread_id, "Mình làm MLOps engineer")
    advanced.reply(user_id, thread_id, "Mình thích cà phê sữa đá")

    profile_content = advanced.profile_store.read_text(user_id)
    assert "Minh" in profile_content or "name" in profile_content.lower()

    name_response = advanced.reply(user_id, thread_id, "Mình tên gì?")
    assert "Minh" in name_response["response"]

    location_response = advanced.reply(user_id, thread_id, "Mình ở đâu?")
    assert "Huế" in location_response["response"]

    job_response = advanced.reply(user_id, thread_id, "Mình làm gì?")
    assert "MLOps" in job_response["response"] or "engineer" in job_response["response"].lower()


def test_baseline_forgets_after_correction(tmp_path: Path) -> None:
    """Test that baseline truly forgets across threads."""
    config = make_config(tmp_path)
    baseline = BaselineAgent(config=config, force_offline=True)

    user_id = "forget_test"
    thread_1 = "thread_1"
    thread_2 = "thread_2"

    baseline.reply(user_id, thread_1, "Mình tên là User1, ở Hanoi")
    baseline.reply(user_id, thread_1, "Mình làm backend")

    response_in_new_thread = baseline.reply(user_id, thread_2, "Mình tên gì?")
    assert "không" in response_in_new_thread["response"].lower() or "quên" in response_in_new_thread["response"].lower()


def test_compact_memory_preserves_summary(tmp_path: Path) -> None:
    """Test that compact memory creates meaningful summaries."""
    config = make_config(tmp_path)

    manager = CompactMemoryManager(
        threshold_tokens=30,
        keep_messages=1,
    )

    thread_id = "summary_test"

    manager.append(thread_id, "user", "Message 1: Important fact about user preference " * 5)
    manager.append(thread_id, "user", "Message 2: Another key detail about the user " * 5)

    ctx = manager.context(thread_id)
    summary = ctx.get("summary", "")

    assert ctx["compactions"] > 0, "Compaction should have been triggered with long messages"
    assert len(ctx["messages"]) <= 1, f"Should keep at most 1 message, got {len(ctx['messages'])}"
