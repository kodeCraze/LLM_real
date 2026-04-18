"""Chat engine with conversation management."""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Iterator
from datetime import datetime
import json

from src.inference.generator import TextGenerator, GenerationConfig


@dataclass
class ChatMessage:
    """Single chat message."""
    role: str  # "system", "user", "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatSession:
    """Chat session with message history."""
    session_id: str
    messages: List[ChatMessage] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    system_prompt: str = "You are a helpful AI assistant."


class ChatEngine:
    """
    Chat engine with conversation management.
    Supports multiple chat templates (ChatML, Vicuna, Llama-2, etc.)
    """

    TEMPLATES = {
        "chatml": {
            "system": "<|im_start|>system\n{message}<|im_end|>\n",
            "user": "<|im_start|>user\n{message}<|im_end|>\n",
            "assistant": "<|im_start|>assistant\n{message}<|im_end|>\n",
            "stop": ["<|im_end|>"],
        },
        "vicuna": {
            "system": "{message}\n\n",
            "user": "USER: {message}\n",
            "assistant": "ASSISTANT: {message}\n",
            "stop": ["</s>"],
        },
        "llama2": {
            "system": "<<SYS>>\n{message}\n<</SYS>>\n\n",
            "user": "[INST] {message} [/INST] ",
            "assistant": "{message} ",
            "stop": ["[INST]"],
        },
        "alpaca": {
            "system": "{message}\n\n",
            "user": "### Instruction:\n{message}\n\n### Response:\n",
            "assistant": "{message}\n",
            "stop": ["###"],
        },
    }

    def __init__(
        self,
        generator: TextGenerator,
        template: str = "chatml",
        max_history: int = 10,
    ):
        self.generator = generator
        self.template = self.TEMPLATES.get(template, self.TEMPLATES["chatml"])
        self.max_history = max_history
        self.sessions: Dict[str, ChatSession] = {}

    def create_session(self, session_id: Optional[str] = None, system_prompt: Optional[str] = None) -> str:
        """Create a new chat session."""
        import uuid

        if session_id is None:
            session_id = str(uuid.uuid4())

        session = ChatSession(
            session_id=session_id,
            system_prompt=system_prompt or "You are a helpful AI assistant.",
        )

        # Add system message
        session.messages.append(ChatMessage(role="system", content=session.system_prompt))

        self.sessions[session_id] = session
        return session_id

    def chat(
        self,
        session_id: str,
        message: str,
        generation_config: Optional[GenerationConfig] = None,
    ) -> str:
        """Send a message and get response."""
        if session_id not in self.sessions:
            session_id = self.create_session(session_id)

        session = self.sessions[session_id]

        # Add user message
        session.messages.append(ChatMessage(role="user", content=message))

        # Format prompt
        prompt = self._format_prompt(session.messages)

        # Generate response
        config = generation_config or GenerationConfig(max_new_tokens=512)
        response = self.generator.generate(prompt, config)

        # Clean up response based on template
        response = self._clean_response(response)

        # Add assistant message
        session.messages.append(ChatMessage(role="assistant", content=response))

        # Trim history if needed
        self._trim_history(session)

        return response

    def chat_stream(
        self,
        session_id: str,
        message: str,
        generation_config: Optional[GenerationConfig] = None,
    ) -> Iterator[str]:
        """Stream chat response."""
        if session_id not in self.sessions:
            session_id = self.create_session(session_id)

        session = self.sessions[session_id]

        # Add user message
        session.messages.append(ChatMessage(role="user", content=message))

        # Format prompt
        prompt = self._format_prompt(session.messages)

        # Stream generation
        config = generation_config or GenerationConfig(max_new_tokens=512)

        full_response = ""
        for token in self.generator.generate_stream(prompt, config):
            full_response += token
            yield token

        # Clean and store
        response = self._clean_response(full_response)
        session.messages.append(ChatMessage(role="assistant", content=response))
        self._trim_history(session)

    def _format_prompt(self, messages: List[ChatMessage]) -> str:
        """Format messages into prompt string."""
        prompt_parts = []

        for msg in messages:
            if msg.role == "system":
                template = self.template["system"]
            elif msg.role == "user":
                template = self.template["user"]
            elif msg.role == "assistant":
                template = self.template["assistant"]
            else:
                continue

            prompt_parts.append(template.format(message=msg.content))

        return "".join(prompt_parts)

    def _clean_response(self, response: str) -> str:
        """Clean up generated response."""
        # Remove stop sequences
        for stop in self.template.get("stop", []):
            if stop in response:
                response = response.split(stop)[0]

        return response.strip()

    def _trim_history(self, session: ChatSession):
        """Trim conversation history to max length."""
        # Keep system message + last max_history messages
        while len(session.messages) > self.max_history + 1:
            # Remove oldest non-system message
            for i, msg in enumerate(session.messages):
                if msg.role != "system":
                    session.messages.pop(i)
                    break

    def get_history(self, session_id: str) -> List[ChatMessage]:
        """Get chat history."""
        if session_id not in self.sessions:
            return []
        return self.sessions[session_id].messages

    def clear_history(self, session_id: str):
        """Clear chat history, keeping system prompt."""
        if session_id in self.sessions:
            session = self.sessions[session_id]
            system_msg = next((m for m in session.messages if m.role == "system"), None)
            session.messages = [system_msg] if system_msg else []

    def delete_session(self, session_id: str):
        """Delete a chat session."""
        if session_id in self.sessions:
            del self.sessions[session_id]

    def export_session(self, session_id: str) -> Dict:
        """Export session as dict."""
        if session_id not in self.sessions:
            return {}

        session = self.sessions[session_id]
        return {
            "session_id": session.session_id,
            "created_at": session.created_at,
            "system_prompt": session.system_prompt,
            "messages": [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.timestamp,
                }
                for msg in session.messages
            ],
        }

    def import_session(self, data: Dict) -> str:
        """Import session from dict."""
        session = ChatSession(
            session_id=data["session_id"],
            system_prompt=data.get("system_prompt", ""),
            created_at=data.get("created_at", datetime.now().isoformat()),
        )

        for msg_data in data.get("messages", []):
            session.messages.append(ChatMessage(
                role=msg_data["role"],
                content=msg_data["content"],
                timestamp=msg_data.get("timestamp", datetime.now().isoformat()),
            ))

        self.sessions[session.session_id] = session
        return session.session_id
