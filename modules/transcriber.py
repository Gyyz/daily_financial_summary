"""
Audio Transcriber
=================
Transcribes audio files to text using faster-whisper.
Supports Chinese/English mixed content with GPU acceleration.
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class Transcriber:
    """Transcribes audio files using faster-whisper."""

    def __init__(self, config: dict):
        self.model_name = config.get("model", "large-v3")
        self.device = config.get("device", "cuda")
        self.compute_type = config.get("compute_type", "float16")
        self.language = config.get("language", None)
        self.beam_size = config.get("beam_size", 5)
        self._model = None

    def _load_model(self):
        """Lazy-load the whisper model."""
        if self._model is None:
            from faster_whisper import WhisperModel

            logger.info(
                f"Loading faster-whisper model: {self.model_name} "
                f"(device={self.device}, compute_type={self.compute_type})"
            )
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
            logger.info("Model loaded successfully")
        return self._model

    def transcribe(self, audio_path: str) -> Optional[str]:
        """
        Transcribe an audio file to text.

        Args:
            audio_path: Path to the audio file (WAV, MP3, etc.)

        Returns:
            Transcribed text string, or None if transcription fails.
        """
        if not Path(audio_path).exists():
            logger.error(f"Audio file not found: {audio_path}")
            return None

        try:
            model = self._load_model()

            logger.info(f"Transcribing: {Path(audio_path).name}")

            segments, info = model.transcribe(
                audio_path,
                beam_size=self.beam_size,
                language=self.language,
                vad_filter=True,           # Voice Activity Detection
                vad_parameters=dict(
                    min_silence_duration_ms=500,
                    speech_pad_ms=200,
                ),
                word_timestamps=False,      # We don't need word-level timestamps
            )

            logger.info(
                f"Detected language: {info.language} "
                f"(probability: {info.language_probability:.2f})"
            )

            # Collect all segment text
            full_text_parts = []
            for segment in segments:
                full_text_parts.append(segment.text.strip())

            full_text = "\n".join(full_text_parts)

            if full_text:
                word_count = len(full_text)
                logger.info(f"Transcription complete: {word_count} characters")
                return full_text
            else:
                logger.warning(f"Empty transcription for {audio_path}")
                return None

        except Exception as e:
            logger.error(f"Transcription failed for {audio_path}: {e}")
            return None

    def transcribe_with_timestamps(self, audio_path: str) -> Optional[list[dict]]:
        """
        Transcribe with segment timestamps (useful for video generation).

        Returns:
            List of dicts with 'start', 'end', 'text' keys.
        """
        if not Path(audio_path).exists():
            logger.error(f"Audio file not found: {audio_path}")
            return None

        try:
            model = self._load_model()

            segments, info = model.transcribe(
                audio_path,
                beam_size=self.beam_size,
                language=self.language,
                vad_filter=True,
            )

            result = []
            for segment in segments:
                result.append({
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip(),
                })

            return result if result else None

        except Exception as e:
            logger.error(f"Timestamped transcription failed: {e}")
            return None
