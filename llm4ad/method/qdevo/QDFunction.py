from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import uuid
from ...base import Function


@dataclass
class QDFunction(Function):
    """Extension of Function that carries an embedding vector/metadata."""
    embedding: Any | None = None
    rank: Any = float('inf')
    error: Any | None = None
    bd: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
