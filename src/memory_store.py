from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in a text string.

    Uses a simple heuristic: approximately 1 token per 4 characters.
    This is a rough approximation suitable for offline benchmarking.

    Args:
        text: The text to estimate tokens for.

    Returns:
        Estimated token count.
    """
    if not text:
        return 0
    stripped = text.strip()
    if not stripped:
        return 0
    return len(stripped) // 4


@dataclass
class UserProfileStore:
    """Persistent storage for User.md profiles.

    Each user gets a markdown file in the profiles directory.
    Supports read, write, and edit operations.
    """

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _slugify(self, user_id: str) -> str:
        """Convert user_id to a safe filename slug."""
        slug = re.sub(r"[^\w\s-]", "", user_id.lower())
        slug = re.sub(r"[_\s]+", "-", slug)
        return slug

    def path_for(self, user_id: str) -> Path:
        """Get the path for a user's profile file.

        Args:
            user_id: The unique identifier for the user.

        Returns:
            Path to the User.md file.
        """
        slug = self._slugify(user_id)
        return self.root_dir / f"{slug}.md"

    def read_text(self, user_id: str) -> str:
        """Read the content of a user's profile.

        Args:
            user_id: The unique identifier for the user.

        Returns:
            The profile content, or a default template if not found.
        """
        path = self.path_for(user_id)
        if path.exists():
            return path.read_text(encoding="utf-8")
        return self._default_template(user_id)

    def _default_template(self, user_id: str) -> str:
        """Generate a default profile template."""
        return f"""# User Profile: {user_id}

## Basic Info

## Preferences
- Response style: (to be filled)

## Interests

## Notes
"""

    def write_text(self, user_id: str, content: str) -> Path:
        """Write content to a user's profile file.

        Args:
            user_id: The unique identifier for the user.
            content: The markdown content to write.

        Returns:
            Path to the written file.
        """
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Edit a user's profile by replacing text.

        Args:
            user_id: The unique identifier for the user.
            search_text: The text to search for.
            replacement: The replacement text.

        Returns:
            True if the edit was successful, False if search_text not found.
        """
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        new_content = content.replace(search_text, replacement, 1)
        self.write_text(user_id, new_content)
        return True

    def file_size(self, user_id: str) -> int:
        """Get the size of a user's profile file in bytes.

        Args:
            user_id: The unique identifier for the user.

        Returns:
            File size in bytes, or 0 if not found.
        """
        path = self.path_for(user_id)
        if path.exists():
            return path.stat().st_size
        return 0

    def facts(self, user_id: str) -> dict[str, str]:
        """Extract facts from a user's profile.

        Args:
            user_id: The unique identifier for the user.

        Returns:
            Dictionary of extracted facts.
        """
        content = self.read_text(user_id)
        facts = {}

        patterns = {
            "name": r"(?:tên|name)[:\s]+([^\n]+)",
            "location": r"(?:nơi ?ở|ở|địa điểm|location)[:\s]+([^\n]+)",
            "profession": r"(?:nghề|làm|profession|job)[:\s]+([^\n]+)",
            "style": r"(?:style|trả lời|response)[:\s]+([^\n]+)",
            "drink": r"(?:đồ uống|coffee|cà phê)[:\s]+([^\n]+)",
            "food": r"(?:món ?ă n|food)[:\s]+([^\n]+)",
        }

        for key, pattern in patterns.items():
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                facts[key] = match.group(1).strip()

        return facts

    def upsert_fact(self, user_id: str, key: str, value: str) -> bool:
        """Insert or update a fact in the user's profile.

        Args:
            user_id: The unique identifier for the user.
            key: The fact key (e.g., "name", "location").
            value: The fact value.

        Returns:
            True if successful.
        """
        content = self.read_text(user_id)

        pattern = rf"(?i)({re.escape(key)})[:\s]+([^\n]+)"
        match = re.search(pattern, content)

        if match:
            new_line = f"- {key}: {value}"
            old_line = match.group(0)
            content = content.replace(old_line, new_line)
        else:
            lines = content.split("\n")
            insert_idx = len(lines)
            for i, line in enumerate(lines):
                if line.startswith("## Notes"):
                    insert_idx = i + 1
                    break
            lines.insert(insert_idx, f"- {key}: {value}")
            content = "\n".join(lines)

        self.write_text(user_id, content)
        return True


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable profile facts from a user message.

    Looks for explicit facts in Vietnamese text and extracts them.
    Skips pure questions that don't provide factual information.

    Args:
        message: The user's message text.

    Returns:
        Dictionary of extracted facts with keys like 'name', 'location', etc.
    """
    facts: dict[str, str] = {}
    msg_lower = message.lower()

    if re.search(r"(?:mình|tôi)\s+tên\s+(?:là\s+)?([A-Za-zÀ-ỹ]+)", msg_lower):
        match = re.search(r"(?:mình|tôi)\s+tên\s+(?:là\s+)?([A-Za-zÀ-ỹ\s]+?)(?:\.|,|$)", message)
        if match:
            facts["name"] = match.group(1).strip()

    locations = ["huế", "đà nẵng", "hà nội", "tp hcm", "hồ chí minh", "đà lạt", "cần thơ"]
    for loc in locations:
        if loc in msg_lower:
            normalized_loc = loc.title()
            if loc == "tp hcm":
                normalized_loc = "TP HCM"
            elif loc == "hồ chí minh":
                normalized_loc = "Hồ Chí Minh"
            facts["location"] = normalized_loc
            break

    professions = {
        "backend engineer": "Backend Engineer",
        "frontend engineer": "Frontend Engineer",
        "fullstack engineer": "Fullstack Engineer",
        "mlops engineer": "MLOps Engineer",
        "data engineer": "Data Engineer",
        "product manager": "Product Manager",
        "devops engineer": "DevOps Engineer",
        "ai engineer": "AI Engineer",
    }
    for pattern, normalized in professions.items():
        if pattern in msg_lower:
            facts["profession"] = normalized
            break

    if "cà phê sữa đá" in msg_lower or "café sữa đá" in msg_lower:
        facts["drink"] = "cà phê sữa đá"
    elif re.search(r"đồ uống(?:ning)? yêu thích là ([^\n.]+)", msg_lower):
        match = re.search(r"đồ uống(?:ning)? yêu thích là ([^\n.]+)", msg_lower)
        if match:
            facts["drink"] = match.group(1).strip()

    if "mì quảng" in msg_lower:
        facts["food"] = "mì Quảng"

    if re.search(r"(?:trả lời|style|kiểu)\s+(?:ngắn gọn|bé nào|ra sao)", msg_lower):
        if "ngắn gọn" in msg_lower:
            facts["style"] = "ngắn gọn"
        elif "bullet" in msg_lower:
            facts["style"] = "bullet points"

    if "corgi" in msg_lower or "chó" in msg_lower:
        if "corgi" in msg_lower:
            match = re.search(r"corgi\s+(?:tên\s+)?([A-Za-zÀ-ỹ]+)", msg_lower)
            if match:
                facts["pet"] = f"corgi tên {match.group(1)}"
            else:
                facts["pet"] = "corgi"

    return facts


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages.

    Args:
        messages: List of message dictionaries with 'role' and 'content' keys.
        max_items: Maximum number of recent messages to include in detail.

    Returns:
        A summary string combining essential information from messages.
    """
    if not messages:
        return ""

    recent = messages[-max_items:] if len(messages) > max_items else messages

    summary_parts = []

    for msg in recent:
        role = msg.get("role", "user")
        content = msg.get("content", "")[:200]
        if content:
            summary_parts.append(f"[{role}]: {content}")

    result = " | ".join(summary_parts)
    if len(result) > 500:
        result = result[:500] + "..."

    return result


@dataclass
class CompactMemoryManager:
    """Manages compact memory for long conversation threads.

    Keeps recent messages in full while summarizing older content
    when the thread exceeds a token threshold.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        """Append a message to a thread and trigger compaction if needed.

        Args:
            thread_id: Unique identifier for the conversation thread.
            role: The role (user/assistant).
            content: The message content.
        """
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }

        thread_state = self.state[thread_id]
        messages: list[dict[str, str]] = thread_state["messages"]
        messages.append({"role": role, "content": content})

        total_tokens = sum(estimate_tokens(msg["content"]) for msg in messages)
        if total_tokens > self.threshold_tokens and len(messages) > self.keep_messages:
            self._compact(thread_id)

    def _compact(self, thread_id: str) -> None:
        """Compact older messages into a summary.

        Args:
            thread_id: The thread to compact.
        """
        if thread_id not in self.state:
            return

        thread_state = self.state[thread_id]
        messages: list[dict[str, str]] = thread_state["messages"]

        if len(messages) <= self.keep_messages:
            return

        old_messages = messages[:-self.keep_messages]
        recent_messages = messages[-self.keep_messages:]

        summary = summarize_messages(old_messages, max_items=6)
        thread_state["summary"] = summary
        thread_state["messages"] = recent_messages
        thread_state["compactions"] = thread_state.get("compactions", 0) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        """Get the current state of a thread.

        Args:
            thread_id: The thread identifier.

        Returns:
            Dictionary with 'messages', 'summary', and 'compactions' keys.
        """
        if thread_id not in self.state:
            return {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def compaction_count(self, thread_id: str) -> int:
        """Get the number of compactions for a thread.

        Args:
            thread_id: The thread identifier.

        Returns:
            Number of times this thread was compacted.
        """
        if thread_id not in self.state:
            return 0
        return self.state[thread_id].get("compactions", 0)

    def prompt_context_tokens(self, thread_id: str) -> int:
        """Estimate prompt tokens for a thread.

        Args:
            thread_id: The thread identifier.

        Returns:
            Estimated token count including summary and recent messages.
        """
        if thread_id not in self.state:
            return 0

        ctx = self.state[thread_id]
        messages: list[dict[str, str]] = ctx["messages"]
        summary = ctx.get("summary", "")

        message_tokens = sum(estimate_tokens(msg["content"]) for msg in messages)
        summary_tokens = estimate_tokens(summary)

        return message_tokens + summary_tokens
