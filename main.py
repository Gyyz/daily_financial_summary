#!/usr/bin/env python3
"""
YouTube Finance Daily Summarizer (v2)
======================================
Async pipeline with multi-LLM support, proxy handling, and retry logic.

1. Fetches new videos from configured YouTube finance channels (concurrent)
2. Downloads and transcribes audio (faster-whisper)
3. Summarizes each video + generates daily aggregate (Ollama → Claude → OpenAI)
4. Generates narrated video (TTS + FFmpeg)
5. Optionally uploads to YouTube

Usage:
    python main.py                  # Run full pipeline
    python main.py --fetch-only     # Only fetch & list today's videos
    python main.py --summary-only   # Only generate summaries (skip video)
    python main.py --dry-run        # Show what would be done
    python main.py --health-check   # Check all backend connectivity
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table

# ---- Setup ----

console = Console()
BASE_DIR = Path(__file__).parent

# Add project root to path so imports work
sys.path.insert(0, str(BASE_DIR))


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


def load_config() -> dict:
    config_path = BASE_DIR / "config.yaml"
    if not config_path.exists():
        console.print("[red]Error: config.yaml not found![/red]")
        sys.exit(1)
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Expand env variables in config values (e.g., ${ANTHROPIC_API_KEY})
    _expand_env_vars(config)
    return config


def _expand_env_vars(obj):
    """Recursively expand ${VAR} references in config strings."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(val, str) and val.startswith("${") and val.endswith("}"):
                env_key = val[2:-1]
                obj[key] = os.environ.get(env_key, "")
            elif isinstance(val, (dict, list)):
                _expand_env_vars(val)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, str) and item.startswith("${") and item.endswith("}"):
                env_key = item[2:-1]
                obj[i] = os.environ.get(env_key, "")
            elif isinstance(item, (dict, list)):
                _expand_env_vars(item)


# ---- Health Check ----

async def run_health_check(config: dict) -> None:
    """Check connectivity to all configured backends."""
    from providers.llm.chain import LLMChain

    console.print(Panel("[bold cyan]Backend Health Check[/bold cyan]"))

    # LLM backends
    sum_config = config.get("summarization", {})
    if "backends" in sum_config:
        chain = LLMChain.from_config(sum_config["backends"])
    else:
        chain = LLMChain.from_legacy_config(sum_config)

    results = await chain.health_check()
    for name, ok in results.items():
        status = "[green]✓ OK[/green]" if ok else "[red]✗ Unavailable[/red]"
        console.print(f"  LLM [{name}]: {status}")

    # Network / proxy
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    if proxy:
        console.print(f"  Proxy: {proxy}")
    else:
        console.print("  Proxy: [yellow]not configured[/yellow]")

    net_config = config.get("network", {})
    if net_config.get("proxy"):
        console.print(f"  Config proxy: {net_config['proxy']}")

    # yt-dlp
    try:
        import subprocess
        result = subprocess.run(["yt-dlp", "--version"], capture_output=True, text=True, timeout=5)
        console.print(f"  yt-dlp: [green]✓ v{result.stdout.strip()}[/green]")
    except Exception:
        console.print("  yt-dlp: [red]✗ not found[/red]")


# ---- Main Pipeline ----

async def run_pipeline(config: dict, args) -> None:
    """Execute the full daily pipeline (async)."""
    from modules.fetcher import YouTubeFetcher
    from modules.transcriber import Transcriber
    from modules.summarizer import Summarizer

    today = datetime.now()
    date_str = today.strftime("%Y-%m-%d")
    output_dir = BASE_DIR / config["output"]["dir"] / date_str
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(__name__)

    # Read proxy from config or env
    net_config = config.get("network", {})
    proxy = net_config.get("proxy") or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    if proxy:
        # Set env for subprocess calls too
        os.environ.setdefault("HTTPS_PROXY", proxy)
        os.environ.setdefault("HTTP_PROXY", proxy)
        console.print(f"[dim]Using proxy: {proxy}[/dim]")

    console.print(Panel(
        f"[bold cyan]每日财经AI简报 - {date_str}[/bold cyan]\n"
        f"频道数量: {len(config['channels'])}",
        title="YouTube Finance Daily v2",
    ))

    # ========== STEP 1: Fetch Videos ==========
    console.print("\n[bold green]📡 Step 1: Fetching today's videos (concurrent)...[/bold green]")

    fetcher = YouTubeFetcher(config, str(output_dir), proxy=proxy)
    videos = await fetcher.fetch_all_channels()

    if not videos:
        console.print("[yellow]⚠ No new videos found today. Exiting.[/yellow]")
        _save_report(output_dir, date_str, [], None, None)
        return

    # Display found videos
    table = Table(title="Today's Videos")
    table.add_column("Channel", style="cyan")
    table.add_column("Title", style="white")
    table.add_column("Published", style="green")
    for v in videos:
        table.add_row(v.channel_name, v.title, v.published.strftime("%H:%M"))
    console.print(table)

    if args.fetch_only:
        console.print("[green]✓ Fetch-only mode. Done![/green]")
        return

    if args.dry_run:
        console.print("[yellow]Dry run - would process these videos.[/yellow]")
        return

    # ========== STEP 2: Download Audio ==========
    console.print("\n[bold green]🎵 Step 2: Downloading audio (concurrent)...[/bold green]")

    videos = await fetcher.download_all_audio(videos)
    console.print(f"[green]✓ Downloaded audio for {len(videos)} video(s)[/green]")

    # ========== STEP 3: Transcribe ==========
    console.print("\n[bold green]📝 Step 3: Transcribing audio...[/bold green]")

    transcriber = Transcriber(config["transcription"])
    for video in videos:
        if video.audio_path:
            # Transcription is CPU/GPU bound — run in thread
            transcript = await asyncio.to_thread(
                transcriber.transcribe, video.audio_path
            )
            if transcript:
                video.transcript = transcript
                t_path = output_dir / f"transcript_{video.video_id}.txt"
                t_path.write_text(transcript, encoding="utf-8")
                console.print(f"  ✓ {video.channel_name}: {len(transcript)} chars")
            else:
                console.print(f"  ✗ {video.channel_name}: transcription failed", style="red")

    # ========== STEP 4: Summarize ==========
    console.print("\n[bold green]🤖 Step 4: Generating summaries...[/bold green]")

    summarizer = Summarizer(config["summarization"])

    # Per-video summaries
    for video in videos:
        summary = await summarizer.summarize_video(video)
        if summary:
            s_path = output_dir / f"summary_{video.video_id}.md"
            s_path.write_text(summary, encoding="utf-8")
            console.print(f"  ✓ {video.channel_name}: summary generated")

    # Daily aggregate
    console.print("\n[bold green]📊 Generating daily aggregate summary...[/bold green]")
    daily_summary = await summarizer.generate_daily_summary(videos)

    if daily_summary:
        summary_path = output_dir / f"daily_summary_{date_str}.md"
        summary_path.write_text(daily_summary, encoding="utf-8")
        console.print(f"[green]✓ Daily summary saved: {summary_path}[/green]")
    else:
        console.print("[red]✗ Failed to generate daily summary[/red]")
        _save_report(output_dir, date_str, videos, None, None)
        return

    if args.summary_only:
        _save_report(output_dir, date_str, videos, daily_summary, None)
        console.print("[green]✓ Summary-only mode. Done![/green]")
        return

    # ========== STEP 5: Generate Video Script ==========
    console.print("\n[bold green]✍️ Step 5: Generating video script...[/bold green]")

    video_script = await summarizer.generate_video_script(daily_summary)
    if video_script:
        script_path = output_dir / f"script_{date_str}.txt"
        script_path.write_text(video_script, encoding="utf-8")
        console.print(f"[green]✓ Script saved: {script_path}[/green]")
    else:
        console.print("[red]✗ Failed to generate video script[/red]")
        _save_report(output_dir, date_str, videos, daily_summary, None)
        return

    # ========== STEP 6: Generate Video ==========
    console.print("\n[bold green]🎬 Step 6: Generating video...[/bold green]")

    from modules.video_gen import VideoGenerator

    video_output_path = str(output_dir / f"daily_finance_{date_str}.mp4")
    video_gen = VideoGenerator(config, str(output_dir / "video_work"))
    result_path = await asyncio.to_thread(
        video_gen.generate,
        script=video_script,
        daily_summary=daily_summary,
        date_str=date_str,
        output_path=video_output_path,
    )

    if result_path:
        console.print(f"[green]✓ Video generated: {result_path}[/green]")
    else:
        console.print("[red]✗ Video generation failed[/red]")

    # ========== STEP 7: Upload to YouTube ==========
    if result_path and config["upload"]["enabled"]:
        console.print("\n[bold green]📤 Step 7: Uploading to YouTube...[/bold green]")

        from modules.uploader import YouTubeUploader

        uploader = YouTubeUploader(config["upload"])
        video_id = uploader.upload(
            video_path=result_path,
            title=f"每日财经AI简报 {date_str}",
            description=(
                f"📊 {date_str} 每日财经AI简报\n\n"
                f"本期总结了以下频道的最新视频：\n"
                + "\n".join(f"- {v.channel_name}: {v.title}" for v in videos)
                + "\n\n⚠️ 本视频由AI自动生成，不构成投资建议。"
            ),
        )
        if video_id:
            console.print(
                f"[green]✓ Uploaded! https://www.youtube.com/watch?v={video_id}[/green]"
            )
    elif result_path:
        console.print("\n[yellow]ℹ YouTube upload is disabled. Enable in config.yaml[/yellow]")

    # ========== Save Report ==========
    _save_report(output_dir, date_str, videos, daily_summary, result_path)

    # ========== Cleanup ==========
    if not config["output"].get("keep_audio", False):
        audio_dir = output_dir / "audio"
        if audio_dir.exists():
            shutil.rmtree(audio_dir)
            logger.info("Cleaned up audio files")

    console.print(Panel(
        f"[bold green]✅ Pipeline complete for {date_str}![/bold green]\n"
        f"Videos processed: {len(videos)}\n"
        f"Output: {output_dir}",
        title="Done",
    ))


def _save_report(output_dir: Path, date_str: str, videos: list,
                 daily_summary: str | None, video_path: str | None) -> None:
    """Save a JSON report of the pipeline run."""
    report = {
        "date": date_str,
        "timestamp": datetime.now().isoformat(),
        "videos_processed": len(videos),
        "videos": [v.to_dict() for v in videos] if videos else [],
        "daily_summary_generated": daily_summary is not None,
        "video_generated": video_path is not None,
        "video_path": video_path,
    }
    report_path = output_dir / f"report_{date_str}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


# ---- CLI ----

def main() -> None:
    parser = argparse.ArgumentParser(
        description="YouTube Finance Daily Summarizer v2"
    )
    parser.add_argument("--fetch-only", action="store_true",
                        help="Only fetch and list today's videos")
    parser.add_argument("--summary-only", action="store_true",
                        help="Generate summaries but skip video generation")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without executing")
    parser.add_argument("--health-check", action="store_true",
                        help="Check connectivity to all backends")
    parser.add_argument("--proxy", type=str, default="",
                        help="HTTP proxy URL (overrides env/config)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)
    config = load_config()

    # CLI proxy override
    if args.proxy:
        config.setdefault("network", {})["proxy"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy
        os.environ["HTTP_PROXY"] = args.proxy

    if args.health_check:
        asyncio.run(run_health_check(config))
        return

    asyncio.run(run_pipeline(config, args))


if __name__ == "__main__":
    main()
