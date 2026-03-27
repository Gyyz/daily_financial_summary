"""
Video Generator
===============
Generates a narrated video from the daily summary.
Pipeline: Text -> TTS Audio -> Visual Slides -> Final Video

Supports:
- GPT-SoVITS (local GPU, open-source, high quality clone) - RECOMMENDED
- edge-tts (free, cloud-based, no GPU needed)
- CosyVoice (local GPU, high quality)
- FFmpeg-based video composition with text overlays
"""

import asyncio
import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import httpx
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


class TTSEngine:
    """Text-to-Speech engine abstraction.

    Supported providers:
    - gpt-sovits:  Local GPU, open-source, high-quality voice cloning (RECOMMENDED)
    - edge-tts:    Free Microsoft cloud TTS, no GPU needed
    - cosyvoice:   Local GPU, Alibaba's multi-lingual TTS
    """

    # Max chars per TTS request to avoid timeouts / OOM on long texts
    CHUNK_MAX_CHARS = 200

    def __init__(self, config: dict):
        self.provider = config.get("provider", "gpt-sovits")
        self.voice = config.get("voice", "zh-CN-YunxiNeural")
        self.rate = config.get("rate", "+10%")
        # GPT-SoVITS settings
        self.sovits_url = config.get("gpt_sovits_url", "http://localhost:9880")
        self.sovits_ref_audio = config.get("gpt_sovits_ref_audio", "")
        self.sovits_ref_text = config.get("gpt_sovits_ref_text", "")
        self.sovits_ref_lang = config.get("gpt_sovits_ref_lang", "zh")
        self.sovits_text_lang = config.get("gpt_sovits_text_lang", "auto")
        self.sovits_media_type = config.get("gpt_sovits_media_type", "wav")

    # ---- Text chunking for long scripts ----

    @staticmethod
    def _split_text_to_chunks(text: str, max_chars: int = 200) -> list[str]:
        """Split long text into sentence-level chunks for TTS.

        GPT-SoVITS works best with short inputs (~100-200 chars).
        Splits on sentence-ending punctuation while keeping chunks under max_chars.
        """
        import re
        # Split on Chinese/English sentence-ending punctuation
        sentences = re.split(r'(?<=[。！？.!?\n])', text)
        chunks = []
        current = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) > max_chars and current:
                chunks.append(current.strip())
                current = sent
            else:
                current += sent
        if current.strip():
            chunks.append(current.strip())
        return chunks

    # ---- GPT-SoVITS ----

    def _generate_gpt_sovits(self, text: str, output_path: str) -> bool:
        """Generate speech using GPT-SoVITS local API server.

        Requires:
            1. Clone: git clone https://github.com/RVC-Boss/GPT-SoVITS
            2. Install dependencies and download pretrained models
            3. Start API: python api_v2.py -a 127.0.0.1 -p 9880
               Or for v3: python GPT-SoVITS-V3-Infer-API/api-v3.py -p 9880
            4. Set ref_audio_path to a short (~3-10s) reference WAV of the target voice

        API endpoint: GET /tts
        Key params: text, text_lang, ref_audio_path, prompt_text, prompt_lang
        """
        import io
        import wave

        if not self.sovits_ref_audio:
            logger.error(
                "GPT-SoVITS requires a reference audio file. "
                "Set gpt_sovits_ref_audio in config.yaml"
            )
            return False

        chunks = self._split_text_to_chunks(text, self.CHUNK_MAX_CHARS)
        logger.info(f"GPT-SoVITS: split text into {len(chunks)} chunks")

        all_audio_data = []

        for i, chunk in enumerate(chunks):
            try:
                params = {
                    "text": chunk,
                    "text_lang": self.sovits_text_lang,
                    "ref_audio_path": self.sovits_ref_audio,
                    "prompt_text": self.sovits_ref_text,
                    "prompt_lang": self.sovits_ref_lang,
                    "media_type": self.sovits_media_type,
                    "streaming_mode": False,
                }

                response = httpx.get(
                    f"{self.sovits_url}/tts",
                    params=params,
                    timeout=120,
                )

                if response.status_code == 200:
                    all_audio_data.append(response.content)
                    logger.debug(f"  Chunk {i+1}/{len(chunks)}: {len(response.content)} bytes")
                else:
                    error_detail = response.text[:300]
                    logger.error(f"  Chunk {i+1} failed ({response.status_code}): {error_detail}")
                    # Continue with remaining chunks rather than failing completely
            except Exception as e:
                logger.error(f"  Chunk {i+1} error: {e}")

        if not all_audio_data:
            logger.error("GPT-SoVITS: no audio generated")
            return False

        # Concatenate all WAV chunks
        if self.sovits_media_type == "wav":
            self._concat_wav_chunks(all_audio_data, output_path)
        else:
            # For non-WAV formats, just concatenate raw bytes
            with open(output_path, "wb") as f:
                for data in all_audio_data:
                    f.write(data)

        if Path(output_path).exists() and Path(output_path).stat().st_size > 0:
            size_mb = Path(output_path).stat().st_size / (1024 * 1024)
            logger.info(f"GPT-SoVITS audio saved: {output_path} ({size_mb:.1f} MB)")
            return True
        return False

    @staticmethod
    def _concat_wav_chunks(chunks: list[bytes], output_path: str):
        """Concatenate multiple WAV byte chunks into a single WAV file."""
        import io
        import wave

        # Read the first chunk to get WAV parameters
        with wave.open(io.BytesIO(chunks[0]), "rb") as first:
            params = first.getparams()
            all_frames = first.readframes(first.getnframes())

        # Read remaining chunks (skip header, just get frames)
        for chunk_data in chunks[1:]:
            try:
                with wave.open(io.BytesIO(chunk_data), "rb") as w:
                    all_frames += w.readframes(w.getnframes())
            except Exception as e:
                logger.warning(f"Skipping corrupted WAV chunk: {e}")

        # Write concatenated WAV
        with wave.open(output_path, "wb") as out:
            out.setparams(params)
            out.writeframes(all_frames)

    # ---- edge-tts ----

    async def _generate_edge_tts(self, text: str, output_path: str) -> bool:
        """Generate speech using edge-tts (free Microsoft TTS)."""
        try:
            import edge_tts

            communicate = edge_tts.Communicate(
                text=text,
                voice=self.voice,
                rate=self.rate,
            )
            await communicate.save(output_path)
            logger.info(f"TTS audio saved: {output_path}")
            return True
        except Exception as e:
            logger.error(f"edge-tts failed: {e}")
            return False

    # ---- CosyVoice ----

    def _generate_cosyvoice(self, text: str, output_path: str) -> bool:
        """Generate speech using CosyVoice (local GPU)."""
        try:
            from cosyvoice import CosyVoice

            model = CosyVoice("CosyVoice-300M-SFT")
            output = model.inference_sft(text, "中文女")

            import torchaudio
            torchaudio.save(output_path, output["tts_speech"], 22050)
            return True
        except ImportError:
            logger.error("CosyVoice not installed. Run: pip install cosyvoice")
            return False
        except Exception as e:
            logger.error(f"CosyVoice failed: {e}")
            return False

    # ---- Dispatcher ----

    def generate(self, text: str, output_path: str) -> bool:
        """Generate TTS audio from text using configured provider."""
        logger.info(f"TTS provider: {self.provider}, text length: {len(text)} chars")

        if self.provider == "gpt-sovits":
            return self._generate_gpt_sovits(text, output_path)
        elif self.provider == "edge-tts":
            # edge-tts is async; create a new event loop safely
            # (asyncio.run() fails if called inside an existing loop context)
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop and loop.is_running():
                # We're inside an active event loop (e.g., called via asyncio.to_thread)
                # Create a fresh loop in this thread
                new_loop = asyncio.new_event_loop()
                try:
                    return new_loop.run_until_complete(
                        self._generate_edge_tts(text, output_path)
                    )
                finally:
                    new_loop.close()
            else:
                return asyncio.run(self._generate_edge_tts(text, output_path))
        elif self.provider == "cosyvoice":
            return self._generate_cosyvoice(text, output_path)
        else:
            logger.error(f"Unknown TTS provider: {self.provider}")
            return False


class VideoComposer:
    """Composes video from text segments and TTS audio."""

    def __init__(self, config: dict, work_dir: str):
        self.config = config
        self.work_dir = Path(work_dir)
        self.frames_dir = self.work_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)

        # Video settings
        self.width, self.height = config.get("resolution", [1920, 1080])
        self.fps = config.get("fps", 30)
        self.bg_color = config.get("bg_color", "#1a1a2e")
        self.text_color = config.get("text_color", "#ffffff")
        self.accent_color = config.get("accent_color", "#e94560")
        self.font_size = config.get("font_size", 42)
        self.title_font_size = config.get("title_font_size", 56)

        # Try to load font
        self.font_path = config.get("font_path", "")
        self._font = None
        self._title_font = None

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont:
        """Load font with fallbacks."""
        font_paths = [
            self.font_path,
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/System/Library/Fonts/PingFang.ttc",       # macOS
            "C:/Windows/Fonts/msyh.ttc",                # Windows
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Fallback
        ]
        for fp in font_paths:
            if fp and os.path.exists(fp):
                try:
                    return ImageFont.truetype(fp, size)
                except Exception:
                    continue
        logger.warning("No CJK font found, using default font")
        return ImageFont.load_default()

    def _wrap_text(self, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
        """Wrap text to fit within max_width pixels."""
        lines = []
        for paragraph in text.split("\n"):
            if not paragraph.strip():
                lines.append("")
                continue

            current_line = ""
            for char in paragraph:
                test_line = current_line + char
                bbox = font.getbbox(test_line)
                if bbox[2] > max_width:
                    if current_line:
                        lines.append(current_line)
                    current_line = char
                else:
                    current_line = test_line
            if current_line:
                lines.append(current_line)

        return lines

    def create_title_frame(self, title: str, date_str: str) -> Image.Image:
        """Create the title/intro frame."""
        img = Image.new("RGB", (self.width, self.height), self.bg_color)
        draw = ImageDraw.Draw(img)
        title_font = self._get_font(self.title_font_size)
        subtitle_font = self._get_font(self.font_size)

        # Draw accent line
        draw.rectangle(
            [(self.width // 2 - 200, self.height // 2 - 120),
             (self.width // 2 + 200, self.height // 2 - 115)],
            fill=self.accent_color,
        )

        # Draw title
        title_bbox = title_font.getbbox(title)
        title_w = title_bbox[2] - title_bbox[0]
        draw.text(
            ((self.width - title_w) / 2, self.height // 2 - 100),
            title,
            fill=self.text_color,
            font=title_font,
        )

        # Draw date
        date_bbox = subtitle_font.getbbox(date_str)
        date_w = date_bbox[2] - date_bbox[0]
        draw.text(
            ((self.width - date_w) / 2, self.height // 2 + 20),
            date_str,
            fill="#888888",
            font=subtitle_font,
        )

        return img

    def create_content_frame(self, section_title: str, content: str,
                              page_num: int = 0) -> Image.Image:
        """Create a content frame with section title and text."""
        img = Image.new("RGB", (self.width, self.height), self.bg_color)
        draw = ImageDraw.Draw(img)
        title_font = self._get_font(self.title_font_size - 8)
        body_font = self._get_font(self.font_size - 4)

        margin = 120
        y = 80

        # Section title with accent bar
        draw.rectangle([(margin - 20, y), (margin - 10, y + 50)], fill=self.accent_color)
        draw.text((margin, y), section_title, fill=self.accent_color, font=title_font)
        y += 80

        # Separator line
        draw.line([(margin, y), (self.width - margin, y)], fill="#333333", width=2)
        y += 30

        # Body text
        max_text_width = self.width - 2 * margin
        lines = self._wrap_text(content, body_font, max_text_width)
        line_height = self.font_size + 12

        for line in lines:
            if y + line_height > self.height - 80:
                break
            draw.text((margin, y), line, fill=self.text_color, font=body_font)
            y += line_height

        # Page number
        page_text = f"— {page_num} —"
        page_bbox = body_font.getbbox(page_text)
        page_w = page_bbox[2] - page_bbox[0]
        draw.text(
            ((self.width - page_w) / 2, self.height - 60),
            page_text,
            fill="#555555",
            font=body_font,
        )

        return img

    def parse_script_to_segments(self, script: str) -> list[dict]:
        """Parse video script into segments for frame generation."""
        segments = []

        # Split by [段落标记] or double newlines
        parts = re.split(r'\[段落标记\]|\n\n+', script)

        for i, part in enumerate(parts):
            text = part.strip()
            if not text:
                continue

            # Auto-detect section type
            if i == 0:
                seg_type = "opening"
            elif i == len(parts) - 1:
                seg_type = "closing"
            else:
                seg_type = "content"

            segments.append({
                "type": seg_type,
                "text": text,
                "index": i,
            })

        return segments


class VideoGenerator:
    """Orchestrates the full video generation pipeline."""

    def __init__(self, config: dict, work_dir: str):
        self.tts_config = config.get("tts", {})
        self.video_config = config.get("video", {})
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

        self.tts = TTSEngine(self.tts_config)
        self.composer = VideoComposer(self.video_config, str(self.work_dir))

    def generate(self, script: str, daily_summary: str,
                 date_str: str, output_path: str) -> Optional[str]:
        """
        Generate a complete video from script text.

        Pipeline:
        1. Split script into segments
        2. Generate TTS audio for each segment
        3. Create visual frames for each segment
        4. Combine audio + frames into final video using FFmpeg
        """
        logger.info("Starting video generation pipeline...")

        segments = self.composer.parse_script_to_segments(script)
        if not segments:
            logger.error("No segments parsed from script")
            return None

        # --- Step 1: Generate TTS audio for full script ---
        # Use correct extension based on TTS provider output format
        tts_ext = "wav" if self.tts.provider == "gpt-sovits" else "mp3"
        full_audio_path = str(self.work_dir / f"narration.{tts_ext}")
        logger.info("Generating TTS narration...")
        if not self.tts.generate(script, full_audio_path):
            logger.error("TTS generation failed")
            return None

        # Get audio duration
        duration = self._get_audio_duration(full_audio_path)
        if not duration:
            logger.error("Could not determine audio duration")
            return None

        logger.info(f"Audio duration: {duration:.1f}s")

        # --- Step 2: Create visual frames ---
        logger.info("Creating visual frames...")
        frame_paths = []

        # Title frame
        title_img = self.composer.create_title_frame("每日财经AI简报", date_str)
        title_path = str(self.work_dir / "frame_000_title.png")
        title_img.save(title_path)
        frame_paths.append(title_path)

        # Content frames - one per segment
        for i, seg in enumerate(segments):
            section_title = {
                "opening": "开场",
                "content": f"要点 {i}",
                "closing": "总结",
            }.get(seg["type"], f"第{i}段")

            frame = self.composer.create_content_frame(
                section_title, seg["text"], page_num=i + 1
            )
            frame_path = str(self.work_dir / f"frame_{i+1:03d}.png")
            frame.save(frame_path)
            frame_paths.append(frame_path)

        # --- Step 3: Create slideshow video with FFmpeg ---
        logger.info("Composing final video with FFmpeg...")

        # Calculate duration per frame
        frame_duration = duration / len(frame_paths)

        # Create FFmpeg concat file
        concat_path = str(self.work_dir / "concat.txt")
        with open(concat_path, "w") as f:
            for fp in frame_paths:
                f.write(f"file '{fp}'\n")
                f.write(f"duration {frame_duration:.2f}\n")
            # Repeat last frame (FFmpeg concat demuxer requirement)
            f.write(f"file '{frame_paths[-1]}'\n")

        # Generate video
        temp_video = str(self.work_dir / "temp_video.mp4")
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", concat_path,
            "-vsync", "vfr",
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "23",
            temp_video,
        ]
        subprocess.run(cmd, capture_output=True, timeout=300)

        # Merge video + audio
        cmd = [
            "ffmpeg", "-y",
            "-i", temp_video,
            "-i", full_audio_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        if result.returncode == 0 and Path(output_path).exists():
            file_size = Path(output_path).stat().st_size / (1024 * 1024)
            logger.info(f"Video generated: {output_path} ({file_size:.1f} MB)")
            return output_path
        else:
            logger.error(f"FFmpeg merge failed: {result.stderr[:500]}")
            return None

    def _get_audio_duration(self, audio_path: str) -> Optional[float]:
        """Get audio file duration in seconds using ffprobe."""
        try:
            result = subprocess.run(
                [
                    "ffprobe", "-v", "quiet",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    audio_path,
                ],
                capture_output=True, text=True, timeout=30,
            )
            return float(result.stdout.strip())
        except Exception as e:
            logger.error(f"ffprobe failed: {e}")
            return None
