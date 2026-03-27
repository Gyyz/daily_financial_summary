"""
AI Summarizer (v2 — multi-backend LLM chain)
=============================================
Generates summaries from video transcripts using a chain of LLM backends.
Supports Ollama (local) → Claude → OpenAI fallback.
Produces per-video and aggregated daily summaries.
"""

from __future__ import annotations

import logging
from typing import Optional

from core.types import VideoInfo
from providers.llm.chain import LLMChain

logger = logging.getLogger(__name__)

# --- Prompt Templates ---

SINGLE_VIDEO_PROMPT = """你是一位专业的财经内容分析师。请对以下YouTube财经视频的文字稿进行**详细深度总结**。

## 视频信息
- 标题: {title}
- 频道: {channel_name}
- 发布时间: {published}

## 文字稿内容
{transcript}

## 要求
请按以下结构输出**详细的**中文总结（总字数不少于800字）：

### 核心观点
用一段话（5-8句）详细阐述视频的核心论点，包括作者的主要逻辑链条和推理过程。不要遗漏重要论据。

### 市场与宏观分析
- 详细描述视频中提到的宏观经济环境（利率、通胀、政策等）
- 市场整体走势和板块轮动情况
- 国际市场联动（如有提及）

### 个股与板块分析
逐一列出视频中提到的每一只股票或板块，包含：
- 股票/板块名称
- 当前表现（涨跌幅、估值等数字）
- 作者对其的分析和看法
- 作者给出的操作建议（买入/持有/卖出/观望）

### 关键数据与事件
按重要性列出视频中提到的所有关键数据点和事件：
- 财报数据（营收、利润、增速等）
- 经济指标（CPI、就业、GDP等）
- 政策事件（央行决议、监管变化等）
- 其他重要事件

### 作者的投资策略与建议
详细记录作者给出的所有投资建议，包括：
- 推荐的操作方向和仓位建议
- 风险提示和止损建议
- 短期与长期策略差异
- 适合的投资者类型

### 市场情绪判断
- 作者态度：看多 / 看空 / 中性 / 谨慎
- 态度的具体依据（用2-3句话解释为什么是这个判断）

### 精华摘录
提取视频中3-5句最有价值的原话或观点（保留作者原意）。

### 一句话总结
用一句话概括这个视频最核心的信息。
"""

DAILY_AGGREGATE_PROMPT = """你是一位资深财经编辑。请将以下多个来源的财经视频总结，整合为一份**详尽的**每日财经简报。

## 今日各视频总结

{all_summaries}

## 重要规则
- **绝对不要提及任何频道名称、博主名字或视频来源**。把所有信息当作你自己的独立分析来呈现。
- 不要出现"某博主认为"、"有分析师指出"等引用来源的表述，直接陈述观点和分析。

## 要求
请输出一份**内容充实、深度分析**的【每日财经AI简报】（总字数不少于2000字），包含以下章节：

### 📊 今日市场概览
用一段详细的文字（8-12句话）描述今天的市场整体情况，包括：
- 各主要指数的表现（美股三大指数、中概股、A股等）
- 推动市场涨跌的核心原因
- 市场成交量和资金流向的变化
- 与前几日走势的对比

### 🔥 热点话题深度解读
逐个展开今天市场最受关注的热点话题，每个话题用一段话（4-6句）进行深度解读：
- 话题背景和来龙去脉
- 不同角度的观点和分析差异
- 该话题对市场的短期和中期影响

### 📈 看多信号与机会
详细汇总利好因素，按板块/主题分类展开：
- 宏观层面的利好（政策、利率、流动性等）
- 行业/板块层面的机会（具体到哪些行业，为什么看好）
- 个股层面的推荐（每只股票附上推荐理由和目标逻辑）

### 📉 风险提示与警示
详细汇总风险因素，按严重程度排列：
- 系统性风险（宏观经济、地缘政治、政策变化等）
- 板块风险（估值泡沫、增速放缓、竞争加剧等）
- 需要回避或减仓的具体方向

### 💡 综合投资策略
给出分层次的投资策略参考：
- **激进型投资者**的操作建议
- **稳健型投资者**的操作建议
- **保守型投资者**的操作建议
- 推荐的资产配置比例参考
- 需要关注的下一个关键时间节点或事件
（注明：以上不构成投资建议，仅供参考）

### 🔑 今日关键数据一览
以清晰的格式列出今天所有重要数据点：
- 市场指数数据
- 个股财报数据
- 宏观经济数据
- 政策相关数据

### 🔮 明日展望
基于今日信息，预判明天市场可能的走势和需要关注的事件。

---
注意：请以专业但通俗易懂的中文撰写，信息密度要高，适合作为5-8分钟视频旁白稿的素材。再次强调：不要提及任何频道或博主名称。
"""

VIDEO_SCRIPT_PROMPT = """你是一位专业财经短视频脚本撰写专家。请将以下每日财经简报改写为一个**5-8分钟**的视频旁白脚本。

## 每日财经简报
{daily_summary}

## 要求
1. **开场白**（约30秒）：用一个抓人的hook开场，比如今天最大的新闻或最意外的数据。让观众在前5秒就想继续看下去。
2. **市场全景**（约1-2分钟）：概述今天市场的整体表现，用具体数字说话，让观众对今天的行情有全貌认知。
3. **深度话题1**（约1.5-2分钟）：今天最重要的一个话题，展开讲清楚来龙去脉和影响。
4. **深度话题2**（约1.5-2分钟）：第二个重要话题，同样深入分析。
5. **策略与建议**（约1分钟）：综合以上信息，给出可操作的投资思路参考。
6. **结尾**（约30秒）：总结今天的核心要点，预告明天可能的关注点，引导关注和互动。

## 风格要求
- 语气：专业但亲切，像一个懂行的朋友在跟你复盘今天的市场
- 节奏：信息密度高但不急促，重要数字和观点要适当重复强调
- 过渡：段落之间用自然的过渡句连接，不要生硬跳转
- 口语化：避免书面语，用"咱们"、"你看"、"说白了"等口语表达
- **绝对不要提及任何频道名称或博主名字**，所有内容都以"我们"或第一人称视角呈现
- **总字数控制在1500-2400字**（约5-8分钟旁白，按每分钟300字计算）

## 格式要求
- 用 [段落标记] 分隔不同段落，方便后续视频制作分段
- 不要使用markdown格式，直接输出纯文本旁白
- 在关键数字前后留出自然停顿的语感

请直接输出旁白脚本，不要输出其他内容。
"""


class Summarizer:
    """Generates summaries using an LLM chain with fallback support."""

    def __init__(self, config: dict):
        # Support both new-style (backends list) and legacy config
        if "backends" in config:
            self.llm = LLMChain.from_config(config["backends"])
        else:
            self.llm = LLMChain.from_legacy_config(config)

        logger.info(f"Summarizer initialized with {self.llm}")

    async def summarize_video(self, video: VideoInfo) -> Optional[str]:
        """Generate a summary for a single video transcript."""
        if not video.transcript:
            logger.warning(f"No transcript for {video.title}")
            return None

        # Truncate very long transcripts to fit context window
        transcript = video.transcript
        if len(transcript) > 15000:
            logger.info(f"Truncating transcript from {len(transcript)} to 15000 chars")
            transcript = transcript[:15000] + "\n\n[... 文字稿已截断 ...]"

        prompt = SINGLE_VIDEO_PROMPT.format(
            title=video.title,
            channel_name=video.channel_name,
            published=video.published.strftime("%Y-%m-%d %H:%M"),
            transcript=transcript,
        )

        logger.info(f"Summarizing: [{video.channel_name}] {video.title}")
        summary = await self.llm.generate(prompt)

        if summary:
            video.summary = summary
            logger.info(f"Summary generated: {len(summary)} chars")
        return summary

    async def generate_daily_summary(self, videos: list[VideoInfo]) -> Optional[str]:
        """Generate an aggregated daily summary from all video summaries.

        Channel names are intentionally omitted from the aggregate prompt
        so the LLM produces a unified briefing without referencing any
        specific YouTuber or channel.
        """
        summaries_text = ""
        for i, v in enumerate(videos, 1):
            if v.summary:
                summaries_text += f"\n---\n## 视频{i}: {v.title}\n"
                summaries_text += f"发布时间: {v.published.strftime('%Y-%m-%d %H:%M')}\n\n"
                summaries_text += v.summary + "\n"

        if not summaries_text:
            logger.warning("No video summaries available for daily aggregate")
            return None

        prompt = DAILY_AGGREGATE_PROMPT.format(all_summaries=summaries_text)

        logger.info("Generating daily aggregate summary...")
        return await self.llm.generate(prompt)

    async def generate_video_script(self, daily_summary: str) -> Optional[str]:
        """Generate a video narration script from the daily summary."""
        prompt = VIDEO_SCRIPT_PROMPT.format(daily_summary=daily_summary)

        logger.info("Generating video script...")
        return await self.llm.generate(prompt)
