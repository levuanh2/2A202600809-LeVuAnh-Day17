from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from model_provider import ProviderConfig

load_dotenv()


@dataclass
class LabConfig:
    """Shared configuration for the lab.

    Attributes:
        base_dir: Path to the repo root.
        data_dir: Path to the benchmark dataset directory.
        state_dir: Path to the state directory for User.md and other persistent data.
        compact_threshold_tokens: Token threshold that triggers compact memory.
        compact_keep_messages: Number of recent messages to keep after compaction.
        model: Configuration for the main chat model.
        judge_model: Configuration for the judge model used in benchmarks.
    """

    base_dir: Path
    data_dir: Path
    state_dir: Path
    compact_threshold_tokens: int
    compact_keep_messages: int
    model: ProviderConfig
    judge_model: ProviderConfig


def load_config(base_dir: Path | None = None) -> LabConfig:
    """Load environment variables and return a LabConfig.

    Args:
        base_dir: Optional path to the repo root. Defaults to the parent of src/.

    Returns:
        A populated LabConfig instance.
    """
    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()

    state_dir = root / "state"
    state_dir.mkdir(exist_ok=True)

    data_dir = root / "data"

    compact_threshold = int(os.getenv("COMPACT_THRESHOLD_TOKENS", "2000"))
    compact_keep = int(os.getenv("COMPACT_KEEP_MESSAGES", "6"))

    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    model_name = os.getenv("LLM_MODEL", "gemini-2.0-flash-lite")
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    api_key = os.getenv("GEMINI_API_KEY")

    if provider == "gemini" and not api_key:
        api_key = os.getenv("GEMINI_API_KEY")

    model = ProviderConfig(
        provider=provider,
        model_name=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=os.getenv("CUSTOM_BASE_URL"),
    )

    judge_provider = os.getenv("JUDGE_PROVIDER", provider)
    judge_model_name = os.getenv("JUDGE_MODEL", model_name)
    judge_api_key = os.getenv("GEMINI_API_KEY")

    judge_model = ProviderConfig(
        provider=judge_provider,
        model_name=judge_model_name,
        temperature=0.0,
        api_key=judge_api_key,
        base_url=os.getenv("CUSTOM_BASE_URL"),
    )

    return LabConfig(
        base_dir=root,
        data_dir=data_dir,
        state_dir=state_dir,
        compact_threshold_tokens=compact_threshold,
        compact_keep_messages=compact_keep,
        model=model,
        judge_model=judge_model,
    )
