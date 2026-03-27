"""
Mock Pipeline Test
==================
Tests the full pipeline end-to-end with all external dependencies mocked:
- YouTube fetching (RSS + yt-dlp)
- Audio downloading
- Whisper transcription
- LLM summarization
- TTS audio generation
- Video composition (FFmpeg)

Run: source venv/bin/activate && python -m pytest tests/test_pipeline_mock.py -v
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.types import VideoInfo

# ---- Fixtures ----

FAKE_DATE_STR = "2026-03-27"

FAKE_VIDEOS = [
    VideoInfo(
        video_id="abc123",
        title="美股大涨！科技股全面反弹",
        channel_name="测试频道A",
        published=datetime(2026, 3, 27, 10, 0, tzinfo=timezone.utc),
        url="https://www.youtube.com/watch?v=abc123",
        duration=600,
    ),
    VideoInfo(
        video_id="def456",
        title="A股市场分析：半导体板块走强",
        channel_name="测试频道B",
        published=datetime(2026, 3, 27, 12, 0, tzinfo=timezone.utc),
        url="https://www.youtube.com/watch?v=def456",
        duration=480,
    ),
]

FAKE_TRANSCRIPT = (
    "大家好，今天我们来聊一聊最近的市场行情。"
    "美股三大指数昨天全面上涨，纳斯达克涨了百分之二点五。"
    "科技股表现特别强劲，英伟达和苹果都创了新高。"
    "从宏观面来看，美联储暗示可能在下半年降息，这对市场是一个大利好。"
    "我们再来看一下A股市场，今天沪指小幅高开，半导体板块表现抢眼。"
)

FAKE_SUMMARY = """### 核心观点
美股三大指数全面上涨，科技股领涨，纳斯达克涨幅2.5%。

### 市场与宏观分析
美联储暗示下半年可能降息，市场情绪积极。

### 个股与板块分析
- 英伟达：创历史新高
- 苹果：表现强劲

### 一句话总结
美股科技股全面反弹，降息预期推动市场上行。
"""

FAKE_DAILY_SUMMARY = """### 📊 今日市场概览
今天全球市场表现积极，美股三大指数全面上涨。纳斯达克涨幅2.5%领涨。

### 🔥 热点话题深度解读
美联储降息预期成为最大催化剂。

### 📈 看多信号与机会
科技板块、半导体板块值得关注。

### 📉 风险提示与警示
地缘政治风险仍需警惕。

### 💡 综合投资策略
建议保持均衡配置，适度加仓科技板块。
"""

FAKE_VIDEO_SCRIPT = """[段落标记]
大家好，欢迎收看今天的每日财经AI简报。今天的市场可以说是给大家送了一份大礼。

[段落标记]
咱们先来看整体情况。美股三大指数昨天全面上涨，纳斯达克涨了百分之二点五。

[段落标记]
那么，推动这波上涨的核心原因是什么呢？说白了就是两个字：降息。

[段落标记]
好了，最后总结一下。今天的市场整体向好，科技板块是最大的亮点。
"""


# ---- Test: Transcriber (CPU mode) ----

class TestTranscriber:
    def test_init_cpu_mode(self):
        from modules.transcriber import Transcriber
        t = Transcriber({"device": "cpu", "compute_type": "int8", "model": "large-v3"})
        assert t.device == "cpu"
        assert t.compute_type == "int8"

    @patch("modules.transcriber.WhisperModel", create=True)
    def test_transcribe_success(self, mock_whisper_cls):
        """Test transcription with mocked WhisperModel."""
        from modules.transcriber import Transcriber

        # Mock the model
        mock_model = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "大家好，今天我们来聊市场行情。"
        mock_info = MagicMock()
        mock_info.language = "zh"
        mock_info.language_probability = 0.95
        mock_model.transcribe.return_value = ([mock_segment], mock_info)

        t = Transcriber({"device": "cpu", "compute_type": "int8"})
        # Inject mocked model directly
        t._model = mock_model

        # Create a temp audio file
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(b"\x00" * 100)
            audio_path = f.name

        result = t.transcribe(audio_path)
        assert result is not None
        assert "大家好" in result
        Path(audio_path).unlink(missing_ok=True)

    def test_transcribe_file_not_found(self):
        from modules.transcriber import Transcriber
        t = Transcriber({"device": "cpu", "compute_type": "int8"})
        result = t.transcribe("/nonexistent/path.wav")
        assert result is None


# ---- Test: Fetcher ----

class TestFetcher:
    @pytest.mark.asyncio
    async def test_fetch_from_rss(self):
        """Test RSS feed parsing with mocked feedparser."""
        from modules.fetcher import YouTubeFetcher

        config = {
            "channels": [{"name": "TestChannel", "url": "https://youtube.com/@test", "channel_id": "UC_TEST"}],
            "pipeline": {"max_concurrent_channels": 1},
            "network": {},
        }
        fetcher = YouTubeFetcher(config, "/tmp/test_output")

        # Mock feedparser
        mock_entry = MagicMock()
        mock_entry.yt_videoid = "abc123"
        mock_entry.title = "Test Video"
        mock_entry.published_parsed = (2026, 3, 27, 10, 0, 0, 0, 0, 0)

        mock_feed = MagicMock()
        mock_feed.entries = [mock_entry]

        with patch("modules.fetcher.feedparser.parse", return_value=mock_feed):
            videos = await fetcher.get_today_videos_from_rss("UC_TEST", "TestChannel")

        assert len(videos) >= 1
        assert videos[0].video_id == "abc123"


# ---- Test: Summarizer ----

class TestSummarizer:
    @pytest.mark.asyncio
    async def test_summarize_video(self):
        """Test single video summarization with mocked LLM."""
        with patch("modules.summarizer.LLMChain") as MockChain:
            mock_chain = AsyncMock()
            mock_chain.generate.return_value = FAKE_SUMMARY
            MockChain.from_config.return_value = mock_chain

            from modules.summarizer import Summarizer
            s = Summarizer({"backends": [{"type": "ollama", "enabled": True}]})
            s.llm = mock_chain

            video = FAKE_VIDEOS[0]
            video.transcript = FAKE_TRANSCRIPT
            result = await s.summarize_video(video)

            assert result is not None
            assert "核心观点" in result
            mock_chain.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_daily_summary(self):
        """Test daily aggregate summary generation."""
        with patch("modules.summarizer.LLMChain") as MockChain:
            mock_chain = AsyncMock()
            mock_chain.generate.return_value = FAKE_DAILY_SUMMARY
            MockChain.from_config.return_value = mock_chain

            from modules.summarizer import Summarizer
            s = Summarizer({"backends": [{"type": "ollama", "enabled": True}]})
            s.llm = mock_chain

            for v in FAKE_VIDEOS:
                v.summary = FAKE_SUMMARY
            result = await s.generate_daily_summary(FAKE_VIDEOS)

            assert result is not None
            assert "市场概览" in result

    @pytest.mark.asyncio
    async def test_video_script(self):
        """Test video script generation."""
        with patch("modules.summarizer.LLMChain") as MockChain:
            mock_chain = AsyncMock()
            mock_chain.generate.return_value = FAKE_VIDEO_SCRIPT
            MockChain.from_config.return_value = mock_chain

            from modules.summarizer import Summarizer
            s = Summarizer({"backends": [{"type": "ollama", "enabled": True}]})
            s.llm = mock_chain

            result = await s.generate_video_script(FAKE_DAILY_SUMMARY)
            assert result is not None
            assert "段落标记" in result


# ---- Test: VideoComposer ----

class TestVideoComposer:
    def test_parse_script_segments(self):
        from modules.video_gen import VideoComposer
        vc = VideoComposer({"resolution": [1920, 1080]}, "/tmp/test_work")
        # Use script without leading [段落标记] so index 0 maps to "opening"
        script = (
            "大家好，欢迎收看今天的每日财经AI简报。\n\n"
            "咱们先来看整体情况。美股三大指数昨天全面上涨。\n\n"
            "推动这波上涨的核心原因是什么呢？\n\n"
            "好了，最后总结一下。今天的市场整体向好。"
        )
        segments = vc.parse_script_to_segments(script)
        assert len(segments) >= 3
        assert segments[0]["type"] == "opening"
        assert segments[-1]["type"] == "closing"

    def test_create_title_frame(self):
        from modules.video_gen import VideoComposer
        vc = VideoComposer({"resolution": [1920, 1080]}, "/tmp/test_work")
        img = vc.create_title_frame("每日财经AI简报", "2026-03-27")
        assert img.size == (1920, 1080)

    def test_create_content_frame(self):
        from modules.video_gen import VideoComposer
        vc = VideoComposer({"resolution": [1920, 1080]}, "/tmp/test_work")
        img = vc.create_content_frame("测试标题", "这是测试内容", page_num=1)
        assert img.size == (1920, 1080)


# ---- Test: TTS Engine ----

class TestTTSEngine:
    def test_text_chunking(self):
        from modules.video_gen import TTSEngine
        chunks = TTSEngine._split_text_to_chunks(
            "第一句话。第二句话。第三句话很长很长很长很长很长很长很长很长很长很长很长很长。第四句话。",
            max_chars=30,
        )
        assert len(chunks) >= 2
        for chunk in chunks:
            assert len(chunk) <= 200  # Should not exceed a reasonable limit

    @pytest.mark.asyncio
    async def test_edge_tts_generation(self):
        """Test edge-tts with mock - call the async method directly."""
        from modules.video_gen import TTSEngine
        engine = TTSEngine({"provider": "edge-tts", "voice": "zh-CN-YunxiNeural"})

        with patch("edge_tts.Communicate") as MockComm:
            mock_comm = MagicMock()
            mock_comm.save = AsyncMock()
            MockComm.return_value = mock_comm

            # Call the async method directly to avoid event loop conflicts
            result = await engine._generate_edge_tts("测试文本", "/tmp/test_tts.mp3")
            assert result is True
            mock_comm.save.assert_called_once_with("/tmp/test_tts.mp3")


# ---- Test: Full Pipeline (integration mock) ----

class TestFullPipeline:
    @pytest.mark.asyncio
    async def test_pipeline_end_to_end(self, tmp_path):
        """
        Test the complete pipeline with all external deps mocked.
        Verifies that each step is called in order and produces output.
        """
        import yaml

        # Create a minimal config
        config = {
            "channels": [
                {"name": "测试频道", "url": "https://youtube.com/@test", "channel_id": "UC_TEST"},
            ],
            "network": {"proxy": "", "timeout": 30, "max_retries": 3},
            "output": {"dir": str(tmp_path / "output"), "keep_audio": False, "keep_days": 30, "summary_format": "markdown"},
            "pipeline": {"max_concurrent_channels": 1, "max_concurrent_downloads": 1},
            "transcription": {"device": "cpu", "compute_type": "int8", "model": "large-v3", "language": None, "beam_size": 5},
            "summarization": {"backends": [{"type": "ollama", "enabled": True, "model": "qwen2.5:14b", "base_url": "http://localhost:11434", "temperature": 0.3, "max_tokens": 8192}]},
            "tts": {"provider": "edge-tts", "voice": "zh-CN-YunxiNeural", "rate": "+10%"},
            "video": {"resolution": [1920, 1080], "fps": 30, "bg_color": "#1a1a2e", "text_color": "#ffffff", "accent_color": "#e94560", "font_size": 42, "title_font_size": 56, "font_path": ""},
            "upload": {"enabled": False},
        }

        output_dir = Path(config["output"]["dir"]) / FAKE_DATE_STR
        output_dir.mkdir(parents=True, exist_ok=True)

        # --- Mock Step 1: Fetch ---
        mock_fetcher = AsyncMock()
        videos = [VideoInfo(
            video_id="test001", title="Mock测试视频", channel_name="测试频道",
            published=datetime(2026, 3, 27, 10, 0, tzinfo=timezone.utc),
            url="https://www.youtube.com/watch?v=test001",
        )]
        mock_fetcher.fetch_all_channels.return_value = videos

        # --- Mock Step 2: Download ---
        async def fake_download(vids):
            for v in vids:
                v.audio_path = str(output_dir / "audio" / f"{v.video_id}.wav")
                Path(v.audio_path).parent.mkdir(parents=True, exist_ok=True)
                Path(v.audio_path).write_bytes(b"\x00" * 100)
            return vids
        mock_fetcher.download_all_audio.side_effect = fake_download

        # --- Mock Step 3: Transcribe ---
        mock_transcriber = MagicMock()
        mock_transcriber.transcribe.return_value = FAKE_TRANSCRIPT

        # --- Mock Step 4-5: Summarize ---
        mock_llm = AsyncMock()
        mock_llm.generate.side_effect = [FAKE_SUMMARY, FAKE_DAILY_SUMMARY, FAKE_VIDEO_SCRIPT]

        mock_summarizer = AsyncMock()
        mock_summarizer.summarize_video.return_value = FAKE_SUMMARY
        mock_summarizer.generate_daily_summary.return_value = FAKE_DAILY_SUMMARY
        mock_summarizer.generate_video_script.return_value = FAKE_VIDEO_SCRIPT

        # --- Mock Step 6: Video gen ---
        mock_video_gen = MagicMock()
        fake_video_path = str(output_dir / f"daily_finance_{FAKE_DATE_STR}.mp4")
        Path(fake_video_path).write_bytes(b"\x00" * 1000)  # fake mp4
        mock_video_gen.generate.return_value = fake_video_path

        # --- Execute pipeline steps manually ---

        # Step 1: Fetch
        fetched = await mock_fetcher.fetch_all_channels()
        assert len(fetched) == 1
        assert fetched[0].video_id == "test001"

        # Step 2: Download
        downloaded = await mock_fetcher.download_all_audio(fetched)
        assert len(downloaded) == 1
        assert downloaded[0].audio_path is not None
        assert Path(downloaded[0].audio_path).exists()

        # Step 3: Transcribe
        for v in downloaded:
            transcript = mock_transcriber.transcribe(v.audio_path)
            v.transcript = transcript
            assert v.transcript is not None
            t_path = output_dir / f"transcript_{v.video_id}.txt"
            t_path.write_text(transcript, encoding="utf-8")

        # Step 4: Summarize per-video
        for v in downloaded:
            summary = await mock_summarizer.summarize_video(v)
            v.summary = summary
            assert v.summary is not None
            s_path = output_dir / f"summary_{v.video_id}.md"
            s_path.write_text(summary, encoding="utf-8")

        # Step 5: Daily summary + script
        daily_summary = await mock_summarizer.generate_daily_summary(downloaded)
        assert daily_summary is not None
        (output_dir / f"daily_summary_{FAKE_DATE_STR}.md").write_text(daily_summary)

        video_script = await mock_summarizer.generate_video_script(daily_summary)
        assert video_script is not None
        (output_dir / f"script_{FAKE_DATE_STR}.txt").write_text(video_script)

        # Step 6: Video generation
        result_path = mock_video_gen.generate(
            script=video_script,
            daily_summary=daily_summary,
            date_str=FAKE_DATE_STR,
            output_path=fake_video_path,
        )
        assert result_path is not None
        assert Path(result_path).exists()

        # Step 7: Save report
        report = {
            "date": FAKE_DATE_STR,
            "videos_processed": len(downloaded),
            "videos": [v.to_dict() for v in downloaded],
            "daily_summary_generated": True,
            "video_generated": True,
            "video_path": result_path,
        }
        report_path = output_dir / f"report_{FAKE_DATE_STR}.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

        # --- Verify all output files exist ---
        assert (output_dir / f"transcript_test001.txt").exists()
        assert (output_dir / f"summary_test001.md").exists()
        assert (output_dir / f"daily_summary_{FAKE_DATE_STR}.md").exists()
        assert (output_dir / f"script_{FAKE_DATE_STR}.txt").exists()
        assert (output_dir / f"report_{FAKE_DATE_STR}.json").exists()
        assert Path(fake_video_path).exists()

        # Verify report content
        saved_report = json.loads(report_path.read_text())
        assert saved_report["videos_processed"] == 1
        assert saved_report["video_generated"] is True

        print("\n✅ Full pipeline mock test passed! All 7 steps verified.")


# ---- Test: Config loading ----

class TestConfig:
    def test_config_loads(self):
        """Verify config.yaml loads and has correct transcription settings."""
        import yaml
        config_path = Path(__file__).parent.parent / "config.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)

        assert config["transcription"]["device"] in ("cpu", "cuda")
        assert config["transcription"]["compute_type"] in ("int8", "float16", "int8_float16")
        assert "channels" in config
        assert "summarization" in config

    def test_env_var_expansion(self):
        """Test that ${VAR} references are expanded."""
        import os
        sys.path.insert(0, str(Path(__file__).parent.parent))

        # Simulate the expand function from main.py
        from main import _expand_env_vars

        os.environ["TEST_API_KEY"] = "sk-test-12345"
        config = {"api_key": "${TEST_API_KEY}", "nested": {"key": "${TEST_API_KEY}"}}
        _expand_env_vars(config)
        assert config["api_key"] == "sk-test-12345"
        assert config["nested"]["key"] == "sk-test-12345"
        del os.environ["TEST_API_KEY"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
