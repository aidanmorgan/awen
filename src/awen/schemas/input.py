"""Input schema for conversation fragments."""

from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, Field


class ConversationFragment(BaseModel):
    """A fragment of conversation containing speaker utterances.

    This is the input to Stage 1 (Extractor).
    """

    fragment_id: str = Field(default_factory=lambda: str(uuid4()))
    text: str = Field(..., min_length=1, description="The conversation text")
    speaker_id: str = Field(..., description="Unique identifier for the speaker")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    context: str | None = Field(default=None, description="Optional conversation context")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "fragment_id": "550e8400-e29b-41d4-a716-446655440000",
                    "text": "I have two rescue dogs, Navi and Kovu",
                    "speaker_id": "user_12345",
                    "timestamp": "2025-11-14T10:30:00Z",
                }
            ]
        }
    }
