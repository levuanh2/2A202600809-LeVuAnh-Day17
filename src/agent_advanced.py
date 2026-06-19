from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    summarize_messages,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    """Context for an agent conversation."""

    user_id: str
    memory_path: str


class AdvancedAgent:
    """Advanced Agent with three memory layers:

    1. Within-session memory (short-term)
    2. Persistent User.md for stable facts
    3. Compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode.

        Args:
            user_id: The user identifier.
            thread_id: The thread/session identifier.
            message: The user's message.

        Returns:
            Response dictionary with tokens and metadata.
        """
        if self.langchain_agent and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Live mode using LangChain agent."""
        raise NotImplementedError("Live mode not fully implemented")

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path with persistent memory.

        1. Extract stable profile facts from the incoming message.
        2. Persist those facts into User.md.
        3. Append the message into compact memory.
        4. Estimate prompt-context load.
        5. Generate a response that can answer long-term recall questions.
        6. Append the assistant reply and update token counters.

        Args:
            user_id: The user identifier.
            thread_id: The thread identifier.
            message: The user's message.

        Returns:
            Response dictionary with tokens and metadata.
        """
        facts = extract_profile_updates(message)
        for key, value in facts.items():
            self.profile_store.upsert_fact(user_id, key, value)

        self.compact_memory.append(thread_id, "user", message)

        response = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(thread_id, "assistant", response)

        assistant_tokens = estimate_tokens(response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + assistant_tokens

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = prompt_tokens

        return {
            "response": response,
            "agent_tokens": assistant_tokens,
            "prompt_tokens": prompt_tokens,
            "thread_id": thread_id,
            "user_id": user_id,
        }

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate a deterministic response using persisted memory.

        The advanced agent can answer questions about:
        - Name, location, profession
        - Preferences and style
        - Facts from User.md
        - Long-term context from compact memory

        Args:
            user_id: The user identifier.
            thread_id: The thread identifier.
            message: The user's message.

        Returns:
            A response string based on persisted memory.
        """
        msg_lower = message.lower()
        profile_content = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary = ctx.get("summary", "")

        facts = self.profile_store.facts(user_id)

        name = facts.get("name", "")
        location = facts.get("location", "")
        profession = facts.get("profession", "")
        style = facts.get("style", "")
        drink = facts.get("drink", "")
        food = facts.get("food", "")

        if "tên gì" in msg_lower or "tên mình" in msg_lower or "biết mình chưa" in msg_lower:
            if name:
                return f"Bạn tên là {name}. Mình đã lưu thông tin này vào User.md."
            return "Mình chưa có thông tin tên của bạn. Bạn có thể cho mình biết tên được không?"

        if "ở đâu" in msg_lower or "nơi ở" in msg_lower or "thành phố" in msg_lower:
            if location:
                return f"Bạn hiện đang ở {location}. Mình đã cập nhật thông tin này."
            return "Mình chưa có thông tin nơi ở của bạn."

        if "nghề" in msg_lower or "làm gì" in msg_lower or "công việc" in msg_lower:
            if profession:
                return f"Bạn đang làm {profession}. Mình nhớ thông tin này từ User.md."
            return "Mình chưa có thông tin nghề nghiệp của bạn."

        if "đồ uống" in msg_lower or "thích uống" in msg_lower:
            if drink:
                return f"Đồ uống yêu thích của bạn là {drink}."
            return "Mình chưa lưu thông tin đồ uống yêu thích của bạn."

        if "món ăn" in msg_lower or "thích ăn" in msg_lower or "food" in msg_lower:
            if food:
                return f"Món ăn yêu thích của bạn là {food}."
            return "Mình chưa có thông tin món ăn yêu thích của bạn."

        if "style" in msg_lower or "trả lời" in msg_lower or "kiểu" in msg_lower:
            if style:
                return f"Bạn thích style trả lời: {style}."
            return "Mình chưa có thông tin về style trả lời bạn thích."

        if "nhớ gì" in msg_lower or "tổng hợp" in msg_lower or "tóm tắt" in msg_lower:
            parts = []
            if name:
                parts.append(f"Tên: {name}")
            if profession:
                parts.append(f"Nghề: {profession}")
            if location:
                parts.append(f"Nơi ở: {location}")
            if drink:
                parts.append(f"Đồ uống: {drink}")
            if food:
                parts.append(f"Món ăn: {food}")
            if style:
                parts.append(f"Style: {style}")
            if parts:
                return "Đây là thông tin mình đã lưu về bạn:\n- " + "\n- ".join(parts)
            return "Mình chưa có nhiều thông tin về bạn. Bạn chia sẻ thêm nhé!"

        if summary and len(summary) > 10:
            return f"Đã nhận được message. {summary[:200]}... Mình sẽ tiếp tục hỗ trợ bạn."

        if "chào" in msg_lower or "xin chào" in msg_lower:
            greeting = "Chào bạn! Mình là advanced agent với 3 lớp memory."
            if name:
                greeting += f" Mình nhớ bạn là {name}."
            return greeting

        if "?" in message or "?" in message:
            return f"Đã nhận được câu hỏi của bạn. Mình đang dùng persistent memory để trả lời."

        if facts:
            return "Đã cập nhật thông tin vào User.md. Cảm ơn bạn đã chia sẻ!"
        return "Đã nhận được message. Thông tin đã được lưu vào compact memory."

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate the context carried into one turn.

        Includes:
        - User.md content
        - Compact summary text
        - Recent kept messages

        Args:
            user_id: The user identifier.
            thread_id: The thread identifier.

        Returns:
            Estimated token count for the prompt context.
        """
        profile_content = self.profile_store.read_text(user_id)
        profile_tokens = estimate_tokens(profile_content)

        ctx = self.compact_memory.context(thread_id)
        summary = ctx.get("summary", "")
        summary_tokens = estimate_tokens(summary)

        messages: list[dict[str, str]] = ctx.get("messages", [])
        messages_tokens = sum(estimate_tokens(msg["content"]) for msg in messages)

        return profile_tokens + summary_tokens + messages_tokens

    def token_usage(self, thread_id: str) -> int:
        """Return cumulative agent token count for one thread.

        Args:
            thread_id: The thread identifier.

        Returns:
            Total tokens generated by the agent in this thread.
        """
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        """Return estimated prompt tokens processed for one thread.

        Args:
            thread_id: The thread identifier.

        Returns:
            Estimated prompt tokens processed.
        """
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        """Return the User.md file size in bytes.

        Args:
            user_id: The user identifier.

        Returns:
            File size in bytes.
        """
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        """Return the number of compactions for a thread.

        Args:
            thread_id: The thread identifier.

        Returns:
            Number of times this thread was compacted.
        """
        return self.compact_memory.compaction_count(thread_id)

    def _maybe_build_langchain_agent(self):
        """Optionally initialize a LangChain agent with tools.

        Design:
        - build_chat_model(self.config.model) for the selected provider
        - Tool to read User.md
        - Tool to write/edit User.md
        - Dynamic prompt that injects profile memory
        - Summarization middleware for long threads
        """
        try:
            model = build_chat_model(self.config.model)
            self.langchain_agent = model
        except Exception:
            pass
