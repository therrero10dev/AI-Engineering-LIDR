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
    """A sliding window of user/assistant pairs, augmented with summary + anchors.

    Three storage slots:

    - ``messages``: the recent sliding window (last ``max_turns`` pairs).
    - ``anchors``: turns flagged by ``AnchorDetector`` as durable commitments
      (signed NDA, frozen scope, compliance context, ...). They live outside the
      sliding window and are never evicted by it.
    - ``summary``: free-text cumulative summary of older non-anchor turns already
      folded away by ``CompressionPolicy``.

    ``to_messages()`` composes them into the array the LLM sees:

        [summary_envelope?] + anchors_in_order + recent_sliding_window

    ``append`` does NOT trim: ``CompressionPolicy.apply`` is the single place that
    decides what to forget (and the only one that may call the LLM to do so).
    """

    max_turns: int = Field(default=6, ge=1)
    messages: list[Message] = Field(default_factory=list)
    anchors: list[Message] = Field(default_factory=list)
    summary: str | None = Field(default=None)

    def append(self, *, user: str, assistant: str) -> None:
        """Add one turn (user message + assistant message)."""
        self.messages.append(Message(role="user", content=user))
        self.messages.append(Message(role="assistant", content=assistant))

    def to_messages(self) -> list[dict[str, str]]:
        """Return the ``messages`` array ready to splice after the system prompt."""
        out: list[dict[str, str]] = []
        if self.summary:
            # Synthetic user message: routes cleanly through any provider, and the
            # bracket marks it as context rather than a live request.
            out.append(
                {
                    "role": "user",
                    "content": (
                        "[Earlier conversation summary - the recent turns "
                        "below are the live thread]\n" + self.summary
                    ),
                }
            )
        for anchor in self.anchors:
            out.append({"role": anchor.role, "content": anchor.content})
        for m in self.messages:
            out.append({"role": m.role, "content": m.content})
        return out

    # Kept for callers written before compression existed.
    get_messages = to_messages


class Session(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    conversation_history: ConversationHistory = Field(default_factory=ConversationHistory)
    project_metadata: ProjectMetadata = Field(default_factory=ProjectMetadata)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    # Cache of the latest tier resolution, exposed by GET /sessions/{id}.
    last_resolved_tier: str | None = None
    last_tier_rule: str | None = None

    def add_message(self, user_message: str, assistant_message: str) -> None:
        """Append one turn to the history and update the timestamp (no trimming)."""
        self.conversation_history.append(user=user_message, assistant=assistant_message)
        self.updated_at = datetime.utcnow()
