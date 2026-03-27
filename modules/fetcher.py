"""
YouTube Video Fetcher (v2 — async + proxy)
==========================================
Discovers and downloads today's videos from configured YouTube channels.
Uses yt-dlp for downloading, YouTube RSS feeds for fast channel scanning.
All network operations are async with retry and proxy support.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import feedparser

from core.http_client import get_proxy_env, get_proxy_url
from core.retry import retry_async
from core.types import VideoInfo

logger = logging.getLogger(__name__)


class YouTubeFetcher:
    """Async YouTube video fetcher with proxy and retry support."""

    RSS_TEMPLATE = "https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"

    def __init__(self, config: dict, work_dir: str, proxy: str | None = None):
        self.config = config
        self.work_dir = Path(work_dir)
        self.audio_dir = self.work_dir / "audio"
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        # Proxy for yt-dlp subprocess
        self.proxy = proxy or get_proxy_url()
        # How many channels to fetch concurrently
        pipeline_config = config.get("pipeline", {})
        self.max_concurrent = pipeline_config.get("max_concurrent_channels", 3)

    # ---- Channel ID resolution ----

    async def resolve_channel_id(self, channel_url: str) -> Optional[str]:
        """Resolve a YouTube channel URL to its channel ID using yt-dlp."""
        try:
            cmd = [
                "yt-dlp",
                "--print", "channel_id",
                "--playlist-items", "1",
                f"{channel_url}/videos",
            ]
            if self.proxy:
                cmd.insert(1, f"--proxy={self.proxy}")

            result = await asyncio.to_thread(
                subprocess.run, cmd,
                capture_output=True, text=True, timeout=60,
                env=get_proxy_env(),
            )
            if result.returncode == 0 and result.stdout.strip():
                channel_id = result.stdout.strip().split("\n")[0]
                logger.info(f"Resolved channel ID: {channel_url} -> {channel_id}")
                return channel_id
        except subprocess.TimeoutExpired:
            logger.error(f"Timeout resolving channel ID for {channel_url}")
        except Exception as e:
            logger.error(f"Failed to resolve channel ID for {channel_url}: {e}")
        return None

    # ---- RSS-based fetching ----

    @retry_async(max_attempts=2, backoff_factor=2.0)
    async def get_today_videos_from_rss(
        self, channel_id: str, channel_name: str, lookback_hours: int = 36
    ) -> list[VideoInfo]:
        """Fetch recent videos from a channel's RSS feed."""
        feed_url = self.RSS_TEMPLATE.format(channel_id=channel_id)
        videos = []
        cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)

        # feedparser is sync — run in thread
        feed = await asyncio.to_thread(feedparser.parse, feed_url)

        for entry in feed.entries:
            published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
            if published >= cutoff:
                video_id = entry.yt_videoid
                video = VideoInfo(
                    video_id=video_id,
                    title=entry.title,
                    channel_name=channel_name,
                    published=published,
                    url=f"https://www.youtube.com/watch?v={video_id}",
                )
                videos.append(video)
                logger.info(f"Found video (RSS): [{channel_name}] {entry.title}")

        return videos

    # ---- yt-dlp-based fetching ----

    @retry_async(max_attempts=2, backoff_factor=3.0)
    async def get_today_videos_via_ytdlp(
        self, channel_url: str, channel_name: str, lookback_hours: int = 36
    ) -> list[VideoInfo]:
        """Fallback: fetch recent videos via yt-dlp (slower but more reliable)."""
        videos = []
        cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)

        cmd = [
            "yt-dlp",
            "--flat-playlist",
            "--print", "%(id)s|%(title)s|%(upload_date)s|%(duration)s",
            "--playlist-items", "1:10",
            "--no-warnings",
            f"{channel_url}/videos",
        ]
        if self.proxy:
            cmd.insert(1, f"--proxy={self.proxy}")

        result = await asyncio.to_thread(
            subprocess.run, cmd,
            capture_output=True, text=True, timeout=120,
            env=get_proxy_env(),
        )

        if result.returncode != 0:
            stderr = result.stderr.strip()
            if stderr:
                logger.error(f"yt-dlp error for {channel_name}: {stderr[:300]}")
            return videos

        for line in result.stdout.strip().split("\n"):
            if not line or "|" not in line:
                continue
            parts = line.split("|", 3)
            if len(parts) < 3:
                continue

            vid_id, title, upload_date = parts[0], parts[1], parts[2]
            duration = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None

            try:
                pub_date = datetime.strptime(upload_date, "%Y%m%d").replace(
                    tzinfo=timezone.utc
                )
            except ValueError:
                continue

            if pub_date >= cutoff.replace(hour=0, minute=0, second=0):
                video = VideoInfo(
                    video_id=vid_id,
                    title=title,
                    channel_name=channel_name,
                    published=pub_date,
                    url=f"https://www.youtube.com/watch?v={vid_id}",
                    duration=duration,
                )
                videos.append(video)
                logger.info(f"Found video (yt-dlp): [{channel_name}] {title}")

        return videos

    # ---- Audio download ----

    async def download_audio(self, video: VideoInfo) -> Optional[str]:
        """Download audio from a YouTube video."""
        output_path = self.audio_dir / f"{video.video_id}.wav"

        if output_path.exists():
            logger.info(f"Audio already exists: {output_path}")
            video.audio_path = str(output_path)
            return str(output_path)

        cmd = [
            "yt-dlp",
            "-x",
            "--audio-format", "wav",
            "--audio-quality", "0",
            "-o", str(output_path.with_suffix(".%(ext)s")),
            "--no-playlist",
            "--sleep-interval", "3",
            "--max-sleep-interval", "6",
            video.url,
        ]
        if self.proxy:
            cmd.insert(1, f"--proxy={self.proxy}")

        try:
            result = await asyncio.to_thread(
                subprocess.run, cmd,
                capture_output=True, text=True, timeout=600,
                env=get_proxy_env(),
            )

            if result.returncode == 0 and output_path.exists():
                video.audio_path = str(output_path)
                logger.info(f"Downloaded audio: {video.title} -> {output_path}")
                return str(output_path)
            else:
                logger.error(f"Audio download failed: {result.stderr[:500]}")
        except subprocess.TimeoutExpired:
            logger.error(f"Audio download timed out for {video.title}")
        except Exception as e:
            logger.error(f"Audio download error for {video.title}: {e}")

        return None

    # ---- Orchestration ----

    async def _fetch_single_channel(
        self, ch: dict, semaphore: asyncio.Semaphore
    ) -> list[VideoInfo]:
        """Fetch videos from one channel (RSS first, yt-dlp fallback)."""
        async with semaphore:
            channel_name = ch["name"]
            channel_url = ch["url"]
            channel_id = ch.get("channel_id", "")

            logger.info(f"Scanning channel: {channel_name}")

            # Resolve channel_id if not cached
            if not channel_id:
                channel_id = await self.resolve_channel_id(channel_url)
                if channel_id:
                    ch["channel_id"] = channel_id

            # Try RSS first
            videos = []
            if channel_id:
                try:
                    videos = await self.get_today_videos_from_rss(channel_id, channel_name)
                except Exception as e:
                    logger.warning(f"RSS failed for {channel_name}: {e}")

            # Fallback to yt-dlp
            if not videos:
                logger.info(f"RSS returned no results, trying yt-dlp for {channel_name}")
                try:
                    videos = await self.get_today_videos_via_ytdlp(channel_url, channel_name)
                except Exception as e:
                    logger.error(f"yt-dlp also failed for {channel_name}: {e}")

            if videos:
                logger.info(f"Found {len(videos)} new video(s) from {channel_name}")
            else:
                logger.info(f"No new videos from {channel_name} today")

            return videos

    async def fetch_all_channels(self) -> list[VideoInfo]:
        """Fetch today's videos from all channels concurrently."""
        semaphore = asyncio.Semaphore(self.max_concurrent)
        tasks = [
            self._fetch_single_channel(ch, semaphore)
            for ch in self.config["channels"]
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_videos = []
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Channel fetch error: {result}")
            elif isinstance(result, list):
                all_videos.extend(result)

        return all_videos

    async def download_all_audio(
        self, videos: list[VideoInfo], max_concurrent: int = 2
    ) -> list[VideoInfo]:
        """Download audio for all discovered videos with concurrency limit."""
        semaphore = asyncio.Semaphore(max_concurrent)

        async def _download(video: VideoInfo) -> Optional[VideoInfo]:
            async with semaphore:
                if await self.download_audio(video):
                    return video
                logger.warning(f"Skipping video (download failed): {video.title}")
                return None

        results = await asyncio.gather(
            *[_download(v) for v in videos], return_exceptions=True
        )
        return [r for r in results if isinstance(r, VideoInfo)]
