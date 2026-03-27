"""
Shared data types for the pipeline.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional


class PipelineStage(str, enum.Enum):
    FETCH = "fetch"
    DOWNLOAD = "download"
    TRANSCRIBE = "transcribe"
    SUMMARIZE = "summarize"
    AGGREGATE = "aggregate"
    VIDEO_SCRIPT = "video_script"
    VIDEO_GEN = "video_gen"
    UPLOAD = "upload"


@dataclass
class VideoInfo:
    """Represents a discovered YouTube video with its processing state."""

    video_id: str
    title: str
    channel_name: str
    published: datetime
    url: str
    duration: Optional[int] = None
    audio_path: Optional[str] = None
    transcript: Optional[str] = None
    summary: Optional[str] = None

    def __repr__(self) -> str:
        return f"VideoInfo({self.channel_name}: {self.title})"

    def to_dict(self) -> dict:
        return {
            "video_id": self.video_id,
            "title": self.title,
            "channel_name": self.channel_name,
            "published": self.published.isoformat(),
            "url": self.url,
            "duration": self.duration,
        }


@dataclass
class PipelineState:
    """Tracks pipeline execution state for checkpoint/resume."""

    date_str: str
    current_stage: PipelineStage = PipelineStage.FETCH
    videos: list[VideoInfo] = field(default_factory=list)
    daily_summary: Optional[str] = None
    video_script: Optional[str] = None
    video_path: Optional[str] = None
    errors: list[dict] = field(default_factory=list)
    completed_stages: list[str] = field(default_factory=list)

    def mark_complete(self, stage: PipelineStage) -> None:
        if stage.value not in self.completed_stages:
            self.completed_stages.append(stage.value)

    def is_complete(self, stage: PipelineStage) -> bool:
        return stage.value in self.completed_stages

    def add_error(self, stage: str, message: str, recoverable: bool = True) -> None:
        self.errors.append({
            "stage": stage,
            "message": message,
            "recoverable": recoverable,
            "timestamp": datetime.now().isoformat(),
        })
