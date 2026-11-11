from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

Role = Literal["user", "assistant"]

class Message(BaseModel):
    role: Role
    content: str

class ProjectMetadata(BaseModel):
    """Distilled facts about the project under estimation.

    Survives history truncation. Updated after each turn.
    """
    project_name: str | None = None
    assumed_team_size: int | None = None
    mentioned_technologies: list[str] = Field(default_factory=list)
    agreed_scope: str | None = None

    def merge(self, update: dict) -> None:
        """Merge newly extracted facts: non-empty scalars overwrite, technologies are unioned."""
        for field in ("project_name", "assumed_team_size", "agreed_scope"):
            value = update.get(field)
            if value not in (None, ""):
                setattr(self, field, value)
        for tech in update.get("mentioned_technologies") or []:
            if isinstance(tech, str) and tech and tech not in self.mentioned_technologies:
                self.mentioned_technologies.append(tech)

class ConversationHistory(BaseModel):
    """A record of the conversation between the user and the assistant.

    Truncated to the last MAX_HISTORY_LENGTH messages.
    """
    messages: list[Message] = Field(default_factory=list)
    max_turns: int = Field(default=6)

    def add_message(self, user_message: str, assistant_message: str) -> None:
        """Add a message to the conversation history and truncate if necessary."""
        self.messages.append(Message(role="user", content=user_message))
        self.messages.append(Message(role="assistant", content=assistant_message))

        self.truncate_history()

    # Truncate history turns if it exceeds the maximum length. A turn is a pair of user and assistant messages.
    def truncate_history(self) -> None:
        """Keep only the last `max_turns` turns (2 messages each).

        Drops oldest messages first. If the list is misaligned (odd length),
        the extra oldest message is dropped too so history starts with a user message.
        """
        max_messages = max(self.max_turns, 0) * 2
        if len(self.messages) > max_messages:
            self.messages = self.messages[len(self.messages) - max_messages:]

        # Ensure history starts on a user message (complete turns only).
        while self.messages and self.messages[0].role != "user":
            self.messages.pop(0)
        if len(self.messages) % 2 != 0:
            self.messages.pop(0)

    def get_messages(self) -> list[Message]:
        """Return the current conversation history."""
        messages = []
        for msg in self.messages:
            messages.append({"role": msg.role, "content": msg.content})
        return messages

class Session(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    conversation_history: ConversationHistory = Field(default_factory=ConversationHistory)
    project_metadata: ProjectMetadata = Field(default_factory=ProjectMetadata)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    def add_message(self, user_message: str, assistant_message: str) -> None:
        """Add a message to the conversation history and update the timestamp."""
        self.conversation_history.add_message(user_message, assistant_message)
        self.updated_at = datetime.utcnow()