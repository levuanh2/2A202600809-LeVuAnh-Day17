from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


@dataclass
class BenchmarkRow:
    """A single row of benchmark results."""

    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk.

    Args:
        path: Path to the JSON file.

    Returns:
        List of conversation dictionaries.
    """
    if not path.exists():
        raise FileNotFoundError(f"Conversation file not found: {path}")

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def recall_points(answer: str, expected: list[str]) -> float:
    """Calculate recall score based on expected facts.

    Args:
        answer: The agent's answer text.
        expected: List of expected fact substrings.

    Returns:
        Score from 0.0 to 1.0 based on how many expected facts are present.
    """
    if not expected:
        return 1.0

    answer_lower = answer.lower()
    matches = sum(1 for exp in expected if exp.lower() in answer_lower)

    if matches == 0:
        return 0.0
    elif matches == len(expected):
        return 1.0
    else:
        return 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight quality score for offline mode.

    Considers:
    - Presence of expected facts
    - Answer length appropriateness
    - Relevance to question

    Args:
        answer: The agent's answer text.
        expected: Expected fact substrings.

    Returns:
        Quality score from 0.0 to 1.0.
    """
    if not answer or len(answer.strip()) == 0:
        return 0.0

    base_score = 0.5

    if expected:
        matches = sum(1 for exp in expected if exp.lower() in answer.lower())
        fact_bonus = (matches / len(expected)) * 0.4
        base_score += fact_bonus

    length = len(answer)
    if 20 <= length <= 300:
        base_score += 0.1

    return min(1.0, base_score)


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> BenchmarkRow:
    """Evaluate one agent over many conversations.

    Steps:
    1. Feed all turns to the agent.
    2. Track agent tokens only.
    3. Track prompt tokens processed.
    4. Ask recall questions in a fresh thread.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.

    Args:
        agent_name: Name of the agent (for reporting).
        agent: The agent instance to evaluate.
        conversations: List of conversation data.
        config: Lab configuration.

    Returns:
        BenchmarkRow with all metrics.
    """
    total_agent_tokens = 0
    total_prompt_tokens = 0
    total_recall = 0.0
    total_quality = 0.0
    recall_count = 0
    total_compactions = 0
    total_memory_growth = 0

    for conv in conversations:
        user_id = conv.get("user_id", "test_user")
        conv_id = conv.get("id", "unknown")
        turns = conv.get("turns", [])
        recall_questions = conv.get("recall_questions", [])

        thread_id = f"benchmark_{conv_id}"

        for turn in turns:
            result = agent.reply(user_id, thread_id, turn)
            total_agent_tokens += result.get("agent_tokens", 0)
            total_prompt_tokens += result.get("prompt_tokens", 0)

        total_compactions += agent.compaction_count(thread_id)

        if hasattr(agent, "memory_file_size"):
            initial_size = getattr(agent, "_initial_memory_size", 0)
            current_size = agent.memory_file_size(user_id)
            total_memory_growth += max(0, current_size - initial_size)

        for rq in recall_questions:
            question = rq.get("question", "")
            expected = rq.get("expected_contains", [])

            test_thread = f"test_{conv_id}"
            response = agent.reply(user_id, test_thread, question)
            answer = response.get("response", "")

            recall_score = recall_points(answer, expected)
            quality_score = heuristic_quality(answer, expected)

            total_recall += recall_score
            total_quality += quality_score
            recall_count += 1

    num_convs = len(conversations)
    avg_recall = total_recall / recall_count if recall_count > 0 else 0.0
    avg_quality = total_quality / recall_count if recall_count > 0 else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=round(avg_recall, 3),
        response_quality=round(avg_quality, 3),
        memory_growth_bytes=total_memory_growth,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a markdown table.

    Args:
        rows: List of BenchmarkRow objects.

    Returns:
        Formatted markdown table string.
    """
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]

    table_data = []
    for row in rows:
        table_data.append([
            row.agent_name,
            f"{row.agent_tokens_only:,}",
            f"{row.prompt_tokens_processed:,}",
            f"{row.recall_score:.2%}",
            f"{row.response_quality:.2%}",
            f"{row.memory_growth_bytes:,}",
            row.compactions,
        ])

    return tabulate(table_data, headers=headers, tablefmt="github")


def run_benchmark_suite(
    name: str,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> list[BenchmarkRow]:
    """Run benchmark suite for both agents.

    Args:
        name: Name of the benchmark suite.
        conversations: List of conversation data.
        config: Lab configuration.

    Returns:
        List of BenchmarkRow results for each agent.
    """
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)

    for conv in conversations:
        user_id = conv.get("user_id", "test_user")
        if hasattr(advanced.profile_store, "read_text"):
            initial_content = advanced.profile_store.read_text(user_id)
            advanced._initial_memory_size = len(initial_content.encode("utf-8"))

    baseline_row = run_agent_benchmark("Baseline", baseline, conversations, config)
    advanced_row = run_agent_benchmark("Advanced", advanced, conversations, config)

    rows = [baseline_row, advanced_row]

    print(format_rows(rows))

    return rows


def main() -> None:
    """Run both benchmark suites.

    Required:
    - Standard benchmark from data/conversations.json
    - Long-context stress benchmark from data/advanced_long_context.json

    Compare:
    - Baseline
    - Advanced
    """
    config = load_config(Path(__file__).resolve().parent.parent)

    data_dir = config.data_dir

    conversations_path = data_dir / "conversations.json"
    stress_path = data_dir / "advanced_long_context.json"

    print("\n" + "="*70)
    print("  DAY 17: MEMORY SYSTEMS FOR AI AGENT - BENCHMARK RESULTS")
    print("="*70)

    standard_convs = load_conversations(conversations_path)
    print(f"\nLoaded {len(standard_convs)} standard conversations")

    standard_rows = run_benchmark_suite("STANDARD BENCHMARK", standard_convs, config)

    if stress_path.exists():
        stress_convs = load_conversations(stress_path)
        print(f"\nLoaded {len(stress_convs)} long-context conversations")

        stress_rows = run_benchmark_suite("LONG-CONTEXT STRESS BENCHMARK", stress_convs, config)

    print("\n" + "="*70)
    print("  BENCHMARK COMPLETE")
    print("="*70)

    print("\n" + format_rows(standard_rows))
    if stress_path.exists():
        print("\n" + format_rows(stress_rows))

    print("\n")


if __name__ == "__main__":
    main()
