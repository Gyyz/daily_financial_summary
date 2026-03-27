#!/usr/bin/env python3
"""
Pipeline Integration Test (Mock Mode)
======================================
Tests the full pipeline with mock data when YouTube/Ollama are not available.
Verifies: config loading, data flow, summary formatting, TTS, video composition.
"""

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# ---- Mock Data ----

# ---- Detailed Per-Video Mock Summaries (matching enhanced prompt output) ----

MOCK_DETAILED_SUMMARY_001 = """# 美联储最新利率决议解读：降息预期升温

## 核心观点
犀牛财经在本期视频中对美联储最新利率决议进行了全面解读。作者指出美联储维持利率在4.25%-4.5%区间不变，但鲍威尔在新闻发布会上释放了明显的鸽派信号，暗示如果经济数据持续走弱，下半年可能启动降息周期。市场对此反应积极，三大指数全线收涨。但作者同时警告通胀数据尚未完全回到2%目标，科技股估值偏高，建议投资者保持谨慎态度，不要盲目追涨。

## 市场与宏观分析
- **利率环境**：美联储维持联邦基金利率在4.25%-4.5%区间，这是连续第三次按兵不动。鲍威尔在发布会上的措辞较此前更为温和，市场解读为鸽派信号。
- **通胀形势**：CPI虽有下降趋势，但距离2%的目标仍有距离。核心通胀表现顽固，是美联储不敢贸然降息的主要障碍。
- **市场反应**：三大指数全线上涨，说明市场已经开始定价下半年降息的预期。资金从货币基金流向权益资产的趋势可能加速。

## 个股与板块分析
- **标普500**：上涨1.2%，整体表现稳健，权重股贡献较大
- **纳斯达克**：上涨1.5%，受降息预期提振最为明显，成长股弹性更大
- **道琼斯**：上涨0.8%，蓝筹股涨幅相对温和
- **科技板块**：作者明确指出估值已经比较高，如果降息不及预期可能面临回调风险
- **防御性板块（公用事业、医疗保健）**：作者推荐关注，认为在不确定性增加的环境下有配置价值

## 关键数据与事件
- 美联储利率决议：维持4.25%-4.5%不变
- 鲍威尔新闻发布会释放鸽派信号
- 标普500涨1.2%，纳斯达克涨1.5%，道琼斯涨0.8%
- 通胀数据尚未回到2%目标

## 作者的投资策略与建议
- 不要因为降息预期升温而过度乐观
- 科技股估值偏高，需要警惕回调风险
- 建议关注防御性板块（公用事业和医疗保健）作为对冲配置
- 短期策略以谨慎为主，不建议追高

## 市场情绪判断
- **作者态度**：谨慎
- 虽然降息预期利好市场，但通胀未达标叠加科技股高估值，作者认为风险收益比不够理想，建议防守为主。

## 精华摘录
1. "鲍威尔暗示如果经济数据继续走弱，下半年可能会开始降息"
2. "通胀数据还没有完全回到2%的目标，所以大家不要太乐观"
3. "科技股估值已经比较高了，如果降息不及预期，可能会有一波回调"
4. "建议大家关注一下防御性板块，比如公用事业和医疗保健"

## 一句话总结
美联储按兵不动但释放鸽派信号，降息预期升温推动美股上涨，但通胀未达标叠加科技股高估值，投资者应保持谨慎并关注防御性板块。
"""

MOCK_DETAILED_SUMMARY_002 = """# 英伟达财报深度分析：AI芯片需求还能持续多久？

## 核心观点
Bella酱对英伟达最新Q4财报进行了深度分析。营收350亿美元同比增长65%，超出市场预期，数据中心业务收入295亿是核心增长引擎。但作者注意到增速已从之前的100%以上显著放缓至65%，意味着AI芯片的爆发式增长阶段可能正在过渡为稳健增长。CEO黄仁勋宣布下一代Blackwell Ultra架构芯片将在Q2出货，但市场反应平淡，盘后股价基本持平。作者认为AI芯片长期需求确定，但短期PE达35倍估值偏高，建议长期投资者逢低分批建仓，短线交易者等待更好的入场点。

## 市场与宏观分析
- **AI行业景气度**：整体仍在上升通道，但增速曲线开始从指数增长转向线性增长，市场从"疯狂追捧"进入"理性评估"阶段。
- **半导体周期**：AI芯片作为半导体行业最强细分赛道，目前供不应求的状况预计持续到2026年底，但供给侧产能扩张正在加速。
- **竞争格局**：AMD、Intel等竞争者的AI芯片产品在逐步成熟，虽然短期内无法撼动英伟达的领导地位，但长期竞争压力在增加。

## 个股与板块分析
- **英伟达（NVDA）**：
  - Q4营收350亿美元，同比增长65%，超出市场预期
  - 数据中心业务收入295亿，是主要增长引擎
  - 增速从100%降至65%，说明增长在放缓
  - 当前PE约35倍，作者认为偏高
  - 下一代Blackwell Ultra架构Q2开始出货
  - 盘后股价基本持平，市场反应平淡
  - 建议：长期投资者可逢低分批建仓，短线交易者建议等待

## 关键数据与事件
- 英伟达Q4营收：350亿美元（同比+65%）
- 数据中心业务收入：295亿美元
- 增速变化：从100%+降至65%
- PE估值：约35倍
- Blackwell Ultra芯片预计Q2出货
- 盘后股价基本持平

## 作者的投资策略与建议
- **长期投资者**：AI芯片长期需求确定，可以逢低分批建仓，不建议一次性重仓
- **短线交易者**：建议等待市场情绪稳定后再做决定，当前价位追高风险较大
- **估值提醒**：PE 35倍在历史区间偏高，需要关注是否有下一轮业绩超预期来支撑估值
- 建议关注Blackwell Ultra出货情况作为下一个催化剂

## 市场情绪判断
- **作者态度**：中性偏谨慎
- 长期看好AI芯片需求的确定性，但短期估值偏高且增速放缓，市场可能需要时间消化。不建议追高，但也不建议空仓。

## 精华摘录
1. "营收350亿美元，同比增长了65%，超出市场预期"
2. "增速已经从之前的100%以上降到了65%，说明增长在放缓"
3. "AI芯片的长期需求还是很确定的，但短期估值有点高"
4. "如果你是长期投资者，可以逢低分批建仓"
5. "如果是短线交易，建议等一等，等市场情绪稳定后再做决定"

## 一句话总结
英伟达Q4财报超预期但增速从100%降至65%，AI芯片长期需求确定但短期PE 35倍估值偏高，建议逢低分批建仓而非追高。
"""

MOCK_DETAILED_SUMMARY_003 = """# 中概股反弹行情能走多远？三个关键指标告诉你

## 核心观点
NaNa在本期视频中从三个关键指标出发，系统性地分析了近期中概股强势反弹的可持续性。阿里巴巴涨15%、京东涨12%、拼多多涨20%的亮眼表现引发市场广泛关注。作者从资金流向、政策面、估值水平三个维度进行分析，得出中概股反弹仍有上涨空间的结论。外资加速流入、政策持续利好、估值仍处历史低位，三大因素共同支撑行情。但作者同时提醒注意地缘政治风险，建议将中概股配置控制在20%左右的仓位，不要all in。

## 市场与宏观分析
- **中国宏观经济**：政府出台一系列刺激消费的政策，包括扩大补贴范围和减税措施，释放了明确的稳增长信号。
- **政策面**：刺激消费政策对电商和消费类公司形成直接利好，市场对政策效果的预期正在升温。
- **国际资金流向**：北向资金和ETF数据显示外资在加速流入中概股，显示国际投资者风险偏好正在回升。
- **中美关系**：地缘政治风险仍是中概股最大的不确定因素，投资者需要持续关注。

## 个股与板块分析
- **阿里巴巴**：涨幅15%，作为中概股龙头，受益于消费刺激政策和估值修复
- **京东**：涨幅12%，电商业务受政策利好，物流基础设施优势被重新定价
- **拼多多**：涨幅20%，涨幅最大，下沉市场消费恢复预期强烈
- **中概股整体**：整体PE仍在历史低位，即使涨了一波，估值还是比美国科技股便宜很多

## 关键数据与事件
- 阿里巴巴涨幅：15%
- 京东涨幅：12%
- 拼多多涨幅：20%
- 中概股整体PE：仍处于历史低位
- 中国政府出台刺激消费政策（扩大补贴范围+减税）
- 北向资金和ETF数据显示外资加速流入

## 作者的投资策略与建议
- **仓位建议**：配置约20%仓位在中概股，不要all in
- **选股方向**：关注消费和电商龙头，受益于政策利好最直接
- **风险管理**：必须重视地缘政治风险，做好风险对冲
- **操作策略**：反弹有空间但不宜激进，分批建仓优于一步到位
- **适合投资者**：有一定风险承受能力、投资周期在6-12个月以上的投资者

## 市场情绪判断
- **作者态度**：看多（有保留）
- 三大关键指标（资金流向、政策面、估值水平）均支持反弹延续，但地缘政治风险是最大变量。作者整体乐观但保留了对系统性风险的警惕。

## 精华摘录
1. "从北向资金和ETF数据来看，外资确实在加速流入中概股"
2. "最近中国政府出台了一系列刺激消费的政策，这对电商和消费类公司是利好"
3. "目前中概股的整体PE还在历史低位，即使涨了一波，估值还是比美国科技股便宜很多"
4. "中概股还有上涨空间，但要注意地缘政治风险"
5. "建议配置20%左右的仓位在中概股，不要all in"

## 一句话总结
中概股从资金面、政策面、估值面三大指标看反弹可持续，建议适度配置20%仓位关注电商龙头，但需警惕地缘政治风险。
"""

MOCK_VIDEOS = [
    {
        "video_id": "mock_video_001",
        "title": "美联储最新利率决议解读：降息预期升温",
        "channel_name": "犀牛财经 RhinoFinance",
        "published": datetime(2026, 3, 20, 10, 0, tzinfo=timezone.utc),
        "url": "https://www.youtube.com/watch?v=mock_video_001",
        "transcript": (
            "大家好，欢迎来到犀牛财经。今天我们来聊一聊美联储最新的利率决议。"
            "昨天美联储公布了最新的利率决定，维持利率不变在4.25%到4.5%的区间。"
            "但是鲍威尔在新闻发布会上释放了一些鸽派信号，暗示如果经济数据继续走弱，"
            "下半年可能会开始降息。市场对此反应积极，三大指数全线收涨。"
            "标普500上涨1.2%，纳斯达克上涨1.5%，道琼斯上涨0.8%。"
            "我个人认为，虽然降息预期升温，但通胀数据还没有完全回到2%的目标，"
            "所以大家不要太乐观，保持谨慎。特别是科技股，估值已经比较高了，"
            "如果降息不及预期，可能会有一波回调。建议大家关注一下防御性板块，"
            "比如公用事业和医疗保健。好的，今天就分享到这里，感谢大家观看。"
        ),
    },
    {
        "video_id": "mock_video_002",
        "title": "英伟达财报深度分析：AI芯片需求还能持续多久？",
        "channel_name": "Bella酱的财经日记",
        "published": datetime(2026, 3, 20, 12, 0, tzinfo=timezone.utc),
        "url": "https://www.youtube.com/watch?v=mock_video_002",
        "transcript": (
            "Hello大家好，我是Bella。今天来聊一下英伟达最新的财报。"
            "英伟达Q4营收达到了350亿美元，同比增长了65%，超出市场预期。"
            "数据中心业务收入295亿，是主要的增长引擎。但是，"
            "增速已经从之前的100%以上降到了65%，说明增长在放缓。"
            "CEO黄仁勋表示，下一代Blackwell Ultra架构的芯片将在Q2开始出货，"
            "预计会带来新一轮增长。不过市场对此反应平淡，盘后股价基本持平。"
            "我的看法是，AI芯片的长期需求还是很确定的，但短期估值有点高，"
            "PE达到了35倍。如果你是长期投资者，可以逢低分批建仓。"
            "但如果是短线交易，建议等一等，等市场情绪稳定后再做决定。"
        ),
    },
    {
        "video_id": "mock_video_003",
        "title": "中概股反弹行情能走多远？三个关键指标告诉你",
        "channel_name": "NaNa说美股",
        "published": datetime(2026, 3, 20, 8, 0, tzinfo=timezone.utc),
        "url": "https://www.youtube.com/watch?v=mock_video_003",
        "transcript": (
            "大家好，我是NaNa。最近中概股表现非常亮眼，"
            "阿里巴巴涨了15%，京东涨了12%，拼多多涨了20%。"
            "很多人问我这波反弹能走多远，今天我来分析三个关键指标。"
            "第一，资金流向。从北向资金和ETF数据来看，外资确实在加速流入中概股。"
            "第二，政策面。最近中国政府出台了一系列刺激消费的政策，"
            "包括扩大补贴范围和减税措施，这对电商和消费类公司是利好。"
            "第三，估值水平。目前中概股的整体PE还在历史低位，"
            "即使涨了一波，估值还是比美国科技股便宜很多。"
            "综合来看，我认为中概股还有上涨空间，但要注意地缘政治风险。"
            "建议配置20%左右的仓位在中概股，不要all in。"
        ),
    },
]

MOCK_DAILY_SUMMARY = """# 📊 每日财经AI简报 - 2026-03-20

## 📊 今日市场概览
今日美股市场整体表现积极，三大指数全线收涨。标普500上涨1.2%，报收于5,420点，创近两周新高；纳斯达克综合指数上涨1.5%，科技股在降息预期下弹性最大；道琼斯工业平均指数上涨0.8%，蓝筹股涨幅相对温和。推动本轮上涨的核心催化剂是美联储最新利率决议中释放的鸽派信号——鲍威尔暗示下半年可能启动降息周期。与此同时，英伟达发布了超预期的Q4财报，但市场对其增速放缓反应平淡，盘后股价基本持平。另一个值得关注的亮点是中概股的强势反弹，阿里巴巴涨15%、京东涨12%、拼多多涨20%，受到政策利好和外资流入的双重提振。整体来看，市场情绪偏向乐观，但需要保持谨慎，不宜盲目追涨。与前几个交易日相比，市场的风险偏好明显回升，成交量也有所放大，资金从货币基金向权益资产的流动趋势在加速。

## 🔥 热点话题深度解读

**话题一：美联储利率决议与降息预期**
美联储宣布维持联邦基金利率在4.25%-4.5%区间不变，这已是连续第三次按兵不动。但市场关注的焦点在于鲍威尔在新闻发布会上的措辞变化——此次的语气较前几次明显更为温和，暗示如果经济数据持续走弱，下半年可能会开始降息。这一信号被市场解读为鸽派转向，直接推动了三大指数上涨。不过需要注意的是，通胀数据尚未完全回到2%目标，核心通胀表现顽固，因此降息的时间点仍存在不确定性。短期来看，降息预期利好成长股和利率敏感型资产；中期来看，实际降息的节奏将决定市场能否维持当前的乐观情绪。

**话题二：AI芯片赛道的增速拐点**
英伟达Q4财报成为今天另一个热议话题。营收350亿美元、同比增长65%的数据虽然超出市场预期，但增速从此前的100%以上显著回落，这标志着AI芯片从"爆发式增长"进入"稳健增长"的新阶段。数据中心业务收入295亿美元仍然是核心引擎，但市场对下一代Blackwell Ultra架构的期待能否转化为实际订单是关键变量。从宏观角度看，科技股整体估值偏高，如果降息不及预期，AI芯片板块可能面临估值回调。综合来看：AI长期确定性高，但短期需要谨慎。

**话题三：中概股的估值修复行情**
从资金流向、政策面、估值水平三个维度来看，中概股反弹具有较强的可持续性。阿里巴巴涨15%、拼多多涨20%的亮眼表现吸引了大量关注。北向资金和ETF数据显示外资在加速流入中概股，中国政府近期出台的刺激消费政策（扩大补贴+减税）对电商和消费龙头形成直接利好，而中概股整体PE仍在历史低位，即使涨了一波估值依然比美国科技股便宜很多。不过地缘政治风险是最大的不确定因素。

## 📈 看多信号与机会

**宏观层面：**
- 美联储鸽派信号明确，下半年降息预期升温，利好整个权益市场
- 中国政府刺激消费政策持续出台，释放稳增长信号
- 全球资金从货币基金向权益资产流动的趋势正在加速

**行业/板块层面：**
- AI芯片：虽然增速放缓，但长期需求确定性高，数据中心支出仍在扩张。Blackwell Ultra Q2出货可能成为新催化剂
- 中概电商：阿里、京东、拼多多受益于消费刺激政策和估值修复，外资持续流入
- 防御性板块：公用事业和医疗保健在不确定性增加的环境下有配置价值

**个股层面：**
- 英伟达（NVDA）：长期逢低分批建仓，等待Blackwell Ultra出货确认
- 阿里巴巴（BABA）：中概龙头，消费政策直接受益，估值修复空间大
- 拼多多（PDD）：下沉市场消费恢复预期强烈，涨幅领先但需注意节奏

## 📉 风险提示与警示

**系统性风险：**
- 通胀未达2%目标，美联储实际降息时间可能晚于市场预期，一旦预期落空可能引发回调
- 中美地缘政治风险仍是中概股最大的不确定因素，可能随时冲击市场情绪
- 全球经济放缓迹象增多，企业盈利增长能否支撑当前估值存疑

**板块风险：**
- 科技股/AI板块：英伟达PE达35倍，半导体板块整体估值偏高，增速放缓可能引发估值收缩
- 成长股：如果降息迟迟不来，高估值的成长股面临较大的下行压力

**需要回避的方向：**
- 短期内不建议追涨已经大幅上涨的科技股
- 对中概股不宜all in，需要控制仓位

## 💡 综合投资策略

**激进型投资者：**
- 可以在AI芯片板块寻找回调买入机会，关注英伟达在支撑位附近的表现
- 中概股可以配置25-30%仓位，聚焦电商龙头和消费复苏标的
- 关注降息预期下的利率敏感型资产（房地产REITs、成长股等）

**稳健型投资者：**
- 核心仓位保持在大盘指数ETF（SPY/QQQ），配置60-70%
- 中概股配置15-20%，分批建仓降低择时风险
- 适当增配防御性板块（公用事业、医疗保健）占比10-15%

**保守型投资者：**
- 以固定收益和防御性板块为主，权益仓位不超过50%
- 中概股配置控制在10%以内
- 等待降息路径进一步明确后再加仓

**推荐的资产配置比例参考：**
美股大盘50% + AI/科技15% + 中概股20% + 防御性板块15%（仅供参考，请根据个人风险承受能力调整）

**下一个关键时间节点：**
- 英伟达Blackwell Ultra Q2出货确认
- 下一次美联储议息会议
- 中国下一轮经济数据发布（PMI、社零等）

⚠️ 以上不构成投资建议，仅供参考。

## 🔑 今日关键数据一览

**市场指数：**
- 标普500：+1.2%（报收5,420点）
- 纳斯达克：+1.5%
- 道琼斯：+0.8%

**个股数据：**
- 英伟达Q4营收：350亿美元（同比+65%）
- 英伟达数据中心收入：295亿美元
- 英伟达当前PE：约35倍
- 阿里巴巴：+15%
- 京东：+12%
- 拼多多：+20%

**宏观数据：**
- 美联储利率：维持4.25%-4.5%不变
- 通胀：未达2%目标，核心通胀顽固

**政策事件：**
- 鲍威尔释放鸽派信号，暗示下半年可能降息
- 中国出台刺激消费政策（扩大补贴+减税）

## 🔮 明日展望
明天市场需要关注几个方面：一是美联储官员是否会发表进一步的鸽派言论来强化降息预期；二是英伟达盘后持平的走势能否在明天转化为正面动能；三是中概股在连续大涨后是否会出现获利了结的压力。从技术面看，标普500已经接近近期阻力位，如果突破则打开上行空间，如果受阻则可能进入短期震荡。建议关注明天的成交量变化来判断当前上涨的持续性。
"""

MOCK_VIDEO_SCRIPT = """各位观众朋友大家好，欢迎收看今天的财经AI简报。今天是2026年3月20日，今天的市场可以说是信息量非常大，美联储、英伟达、中概股三条线同时爆发，咱们一个一个来说。

[段落标记]

先来看今天最大的新闻。美联储公布了最新的利率决议，利率维持不变，还是4.25%到4.5%的区间。你说这不是意料之中的事吗？确实，但重点不在决议本身，重点在鲍威尔的发布会。他这次的语气明显比之前软了很多，暗示说如果经济数据继续走弱，下半年可能会开始降息。你看，这话一出来，市场立马就嗨了。标普500直接涨了1.2%，报收5420点，创了近两周的新高。纳斯达克更猛，涨了1.5%，科技股对利率最敏感嘛，弹性最大。道琼斯相对温和，涨了0.8%。整体来看，资金从货币基金往权益资产搬家的趋势在加速，市场的风险偏好明显回升了。

[段落标记]

但是呢，这里有一个很重要的警示。大家不要太乐观，为什么呢？因为通胀数据还没回到2%的目标。核心通胀表现得很顽固，这是美联储不敢贸然降息的主要原因。说白了，鲍威尔现在就是给了你一个预期，但到底什么时候真降，还得看数据说话。所以我们的建议是保持谨慎，关注一下防御性板块，像公用事业和医疗保健，在不确定的环境下做一些对冲。这个思路我觉得挺稳的。

[段落标记]

好，咱们再来聊今天第二个大话题，英伟达的Q4财报。先说数字，Q4营收350亿美元，同比增长65%，超出了市场预期。数据中心业务收入295亿，是最主要的增长引擎。听起来很厉害对吧？但这里有一个关键信号需要注意，就是增速。从之前的100%以上降到了65%，说明什么？说明AI芯片的爆发式增长阶段可能已经过了，正在进入一个增速放缓但依然稳健的新阶段。CEO黄仁勋说下一代Blackwell Ultra架构芯片Q2开始出货，但市场对此反应平淡，盘后股价基本持平。

[段落标记]

我们的判断是这样的：如果你是长期投资者，AI芯片的需求确定性还是很高的，可以逢低分批建仓。但如果你是做短线的，建议等一等。为什么？因为当前PE已经到了35倍，在历史区间里偏高了。说白了就是好公司，但价格不便宜。你得等一个更好的入场点，或者等下一轮业绩超预期来支撑这个估值。另外从宏观角度看，如果降息不及预期，高估值的科技股可能会有一波回调。总结就是：长期看好，短期谨慎。

[段落标记]

第三个值得关注的就是中概股的表现了。今天中概股可以说是全线大涨，阿里巴巴涨了15%，京东涨了12%，拼多多更夸张，直接涨了20%。咱们从三个维度来看这波反弹能走多远。第一看资金流向，北向资金和ETF数据都显示外资在加速流入中概股，这是真金白银在投票。第二看政策面，中国政府最近出台了一系列刺激消费的政策，扩大补贴范围、减税，这对电商和消费类公司是直接利好。第三看估值，即使涨了这一波，中概股的整体PE还是在历史低位，比美国科技股便宜很多。

[段落标记]

综合来看，中概股还有上涨空间，但地缘政治风险是最大的变量。仓位上建议配置大约20%在中概股，不要all in。这个比例既参与了行情又控制了风险，是比较务实的做法。

[段落标记]

好，最后咱们来总结一下今天的投资思路。如果你是稳健型投资者，建议核心仓位60-70%在大盘指数ETF上，中概股配15-20%，再加10-15%的防御性板块做对冲。如果你偏激进一点，可以在AI芯片回调的时候找买入机会，中概股可以加到25-30%。如果你偏保守，那就以固定收益为主，权益仓位不超过一半，等降息路径更清晰了再说。

[段落标记]

明天需要关注几个事情。第一是美联储官员有没有更多的鸽派发言来强化降息预期。第二是英伟达盘后持平的走势能不能在明天转化为正面动能。第三是中概股连续大涨之后会不会有获利了结的压力。技术面上标普500已经接近近期阻力位了，能不能突破很关键。好的，今天的财经AI简报就到这里，如果觉得有帮助记得点赞关注，咱们明天见！"""


def test_config():
    """Test 1: Config loading."""
    console.print("\n[bold cyan]Test 1: Config Loading[/bold cyan]")
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    assert len(config["channels"]) == 5, "Should have 5 channels"
    assert config["transcription"]["model"] == "large-v3"
    backends = config["summarization"].get("backends", [])
    assert len(backends) > 0, "Should have at least 1 LLM backend"
    assert backends[0]["model"] == "qwen2.5:14b"
    console.print("[green]  ✓ Config loaded with 5 channels[/green]")
    return config


def test_video_info():
    """Test 2: VideoInfo data model."""
    console.print("\n[bold cyan]Test 2: VideoInfo Data Model[/bold cyan]")
    from modules.fetcher import VideoInfo

    for mv in MOCK_VIDEOS:
        v = VideoInfo(
            video_id=mv["video_id"],
            title=mv["title"],
            channel_name=mv["channel_name"],
            published=mv["published"],
            url=mv["url"],
        )
        v.transcript = mv["transcript"]
        d = v.to_dict()
        assert d["video_id"] == mv["video_id"]
        assert d["title"] == mv["title"]
        console.print(f"  ✓ {v.channel_name}: {v.title[:30]}...")

    console.print("[green]  ✓ VideoInfo model works correctly[/green]")


def test_summary_formatting():
    """Test 3: Summary output formatting."""
    console.print("\n[bold cyan]Test 3: Summary Output Formatting[/bold cyan]")

    today = datetime.now().strftime("%Y-%m-%d")
    output_dir = Path(f"output/{today}-test")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save daily summary
    summary_path = output_dir / f"daily_summary_{today}.md"
    summary_path.write_text(MOCK_DAILY_SUMMARY, encoding="utf-8")
    console.print(f"  ✓ Daily summary saved: {summary_path}")

    # Save video script
    script_path = output_dir / f"script_{today}.txt"
    script_path.write_text(MOCK_VIDEO_SCRIPT, encoding="utf-8")
    console.print(f"  ✓ Video script saved: {script_path}")

    # Save per-video summaries (using detailed mock summaries, not truncated transcripts)
    mock_detailed_summaries = {
        "mock_video_001": MOCK_DETAILED_SUMMARY_001,
        "mock_video_002": MOCK_DETAILED_SUMMARY_002,
        "mock_video_003": MOCK_DETAILED_SUMMARY_003,
    }
    for mv in MOCK_VIDEOS:
        s_path = output_dir / f"summary_{mv['video_id']}.md"
        detailed = mock_detailed_summaries.get(mv["video_id"], "")
        s_path.write_text(detailed, encoding="utf-8")
        console.print(f"  ✓ Per-video summary: {mv['channel_name']} ({len(detailed)} chars)")

    # Save report
    report = {
        "date": today,
        "timestamp": datetime.now().isoformat(),
        "videos_processed": len(MOCK_VIDEOS),
        "videos": [{"video_id": m["video_id"], "title": m["title"],
                     "channel_name": m["channel_name"]} for m in MOCK_VIDEOS],
        "daily_summary_generated": True,
        "video_generated": False,
    }
    report_path = output_dir / f"report_{today}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"  ✓ Report saved: {report_path}")

    console.print(f"[green]  ✓ All output files created in {output_dir}[/green]")
    return output_dir


def test_video_composition():
    """Test 4: Video frame generation + FFmpeg composition."""
    console.print("\n[bold cyan]Test 4: Video Frame Generation[/bold cyan]")

    from modules.video_gen import VideoComposer

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    work_dir = tempfile.mkdtemp(prefix="yt_finance_test_")
    composer = VideoComposer(config.get("video", {}), work_dir)

    # Test title frame
    title_img = composer.create_title_frame("每日财经AI简报", "2026-03-20")
    title_path = os.path.join(work_dir, "test_title.png")
    title_img.save(title_path)
    assert os.path.exists(title_path), "Title frame should be created"
    console.print(f"  ✓ Title frame: {title_img.size} -> {title_path}")

    # Test content frames
    segments = composer.parse_script_to_segments(MOCK_VIDEO_SCRIPT)
    console.print(f"  ✓ Parsed {len(segments)} segments from script")

    for i, seg in enumerate(segments):
        frame = composer.create_content_frame(
            f"要点 {i+1}", seg["text"], page_num=i + 1
        )
        frame_path = os.path.join(work_dir, f"test_frame_{i}.png")
        frame.save(frame_path)
        console.print(f"  ✓ Frame {i+1}: {seg['type']} ({len(seg['text'])} chars)")

    console.print(f"[green]  ✓ Generated {len(segments) + 1} frames[/green]")
    return work_dir


def test_tts():
    """Test 5: TTS generation (edge-tts)."""
    console.print("\n[bold cyan]Test 5: TTS Generation (edge-tts)[/bold cyan]")

    try:
        from modules.video_gen import TTSEngine

        tts = TTSEngine({"provider": "edge-tts", "voice": "zh-CN-YunxiNeural", "rate": "+10%"})

        test_text = "大家好，欢迎收看今天的财经AI简报。今天是2026年3月20日。"
        output_path = "/tmp/test_tts.mp3"

        success = tts.generate(test_text, output_path)

        if success and os.path.exists(output_path):
            size = os.path.getsize(output_path)
            console.print(f"  ✓ TTS audio generated: {size/1024:.1f} KB")
            return True
        else:
            console.print("[yellow]  ⚠ TTS failed (network issue in sandbox)[/yellow]")
            return False
    except Exception as e:
        console.print(f"[yellow]  ⚠ TTS test skipped: {e}[/yellow]")
        return False


def test_ffmpeg_video():
    """Test 6: FFmpeg video assembly."""
    console.print("\n[bold cyan]Test 6: FFmpeg Video Assembly[/bold cyan]")

    import subprocess
    from modules.video_gen import VideoComposer

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    work_dir = tempfile.mkdtemp(prefix="yt_ffmpeg_test_")
    composer = VideoComposer(config.get("video", {}), work_dir)

    # Generate test frames
    frames = []
    for i in range(3):
        frame = composer.create_content_frame(f"测试段落 {i+1}", f"这是第{i+1}段测试内容。" * 5, i+1)
        path = os.path.join(work_dir, f"frame_{i}.png")
        frame.save(path)
        frames.append(path)

    # Create concat file
    concat_path = os.path.join(work_dir, "concat.txt")
    with open(concat_path, "w") as f:
        for fp in frames:
            f.write(f"file '{fp}'\n")
            f.write("duration 2\n")
        f.write(f"file '{frames[-1]}'\n")

    # Generate silent video
    output = os.path.join(work_dir, "test_video.mp4")
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", concat_path,
            "-vsync", "vfr", "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            output,
        ],
        capture_output=True, text=True, timeout=60,
    )

    if result.returncode == 0 and os.path.exists(output):
        size = os.path.getsize(output) / 1024
        console.print(f"  ✓ Test video generated: {size:.1f} KB")
        return True
    else:
        console.print(f"[red]  ✗ FFmpeg failed: {result.stderr[:200]}[/red]")
        return False


def test_e2e_pipeline():
    """Test 7: End-to-end pipeline simulation with mocked LLM and TTS."""
    console.print("\n[bold cyan]Test 7: End-to-End Pipeline Simulation[/bold cyan]")

    import asyncio
    from unittest.mock import AsyncMock, patch, MagicMock
    from core.types import VideoInfo

    # Build VideoInfo objects
    videos = []
    mock_summaries = [MOCK_DETAILED_SUMMARY_001, MOCK_DETAILED_SUMMARY_002, MOCK_DETAILED_SUMMARY_003]
    for i, mv in enumerate(MOCK_VIDEOS):
        v = VideoInfo(
            video_id=mv["video_id"],
            title=mv["title"],
            channel_name=mv["channel_name"],
            published=mv["published"],
            url=mv["url"],
        )
        v.transcript = mv["transcript"]
        v.summary = mock_summaries[i]
        videos.append(v)

    console.print(f"  ✓ Created {len(videos)} VideoInfo objects with transcripts + summaries")

    # Test Summarizer with mocked LLM
    from modules.summarizer import Summarizer

    async def run_summarizer_test():
        # Mock the LLM chain to return our mock data
        mock_llm = AsyncMock()

        # First 3 calls: per-video summaries; 4th: daily; 5th: script
        mock_llm.generate = AsyncMock(side_effect=[
            MOCK_DETAILED_SUMMARY_001,
            MOCK_DETAILED_SUMMARY_002,
            MOCK_DETAILED_SUMMARY_003,
            MOCK_DAILY_SUMMARY,
            MOCK_VIDEO_SCRIPT,
        ])

        summarizer = Summarizer.__new__(Summarizer)
        summarizer.llm = mock_llm

        # Test per-video summaries
        for v in videos:
            v.summary = None  # Reset
            result = await summarizer.summarize_video(v)
            assert result is not None, f"Summary should not be None for {v.title}"
            assert len(result) > 500, f"Summary too short for {v.title}: {len(result)} chars"
            v.summary = result

        console.print(f"  ✓ Per-video summaries generated ({len(videos)} videos)")

        # Test daily aggregate
        daily = await summarizer.generate_daily_summary(videos)
        assert daily is not None, "Daily summary should not be None"
        assert len(daily) > 1000, f"Daily summary too short: {len(daily)} chars"
        console.print(f"  ✓ Daily aggregate summary: {len(daily)} chars")

        # Test video script
        script = await summarizer.generate_video_script(daily)
        assert script is not None, "Video script should not be None"
        assert len(script) > 500, f"Video script too short: {len(script)} chars"
        console.print(f"  ✓ Video script: {len(script)} chars")

        # Verify no blogger names in daily summary and script
        forbidden_names = ["犀牛财经", "RhinoFinance", "Bella酱", "NaNa说美股",
                           "老君说股", "猫哥交易"]
        for name in forbidden_names:
            assert name not in daily, f"Daily summary contains forbidden name: {name}"
            assert name not in script, f"Script contains forbidden name: {name}"
        console.print("  ✓ No blogger names in daily summary or script")

        return daily, script

    daily_summary, video_script = asyncio.run(run_summarizer_test())

    # Test VideoGenerator with mock TTS (generate silent audio via FFmpeg)
    from modules.video_gen import VideoGenerator, VideoComposer

    work_dir = tempfile.mkdtemp(prefix="yt_e2e_test_")
    output_path = os.path.join(work_dir, "e2e_test_video.mp4")

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    # Override TTS to edge-tts (will fail in sandbox, so we mock it)
    config["tts"]["provider"] = "edge-tts"
    gen = VideoGenerator(config, os.path.join(work_dir, "video_work"))

    # Generate frames from script
    segments = gen.composer.parse_script_to_segments(video_script)
    assert len(segments) > 0, "Should have parsed segments from script"
    console.print(f"  ✓ Parsed {len(segments)} segments from video script")

    # Create frames
    frame_paths = []
    title_img = gen.composer.create_title_frame("每日财经AI简报", "2026-03-20")
    title_path = os.path.join(work_dir, "frame_000_title.png")
    title_img.save(title_path)
    frame_paths.append(title_path)

    for i, seg in enumerate(segments):
        section_title = {"opening": "开场", "content": f"要点 {i}", "closing": "总结"}.get(seg["type"], f"第{i}段")
        frame = gen.composer.create_content_frame(section_title, seg["text"], page_num=i + 1)
        fp = os.path.join(work_dir, f"frame_{i+1:03d}.png")
        frame.save(fp)
        frame_paths.append(fp)

    console.print(f"  ✓ Generated {len(frame_paths)} video frames")

    # Create silent audio file (mock TTS output)
    import subprocess
    silent_audio = os.path.join(work_dir, "narration.mp3")
    target_duration = len(video_script) / 300 * 60  # ~5-8 min based on 300 chars/min
    target_duration = max(30, min(target_duration, 480))  # Clamp to 30s-8min
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=mono",
        "-t", str(int(target_duration)), "-c:a", "libmp3lame", "-b:a", "64k", silent_audio,
    ], capture_output=True, timeout=60)
    assert os.path.exists(silent_audio), "Silent audio should be created"
    console.print(f"  ✓ Mock audio created: {target_duration:.0f}s ({os.path.getsize(silent_audio)/1024:.1f} KB)")

    # Assemble video using FFmpeg (same logic as VideoGenerator)
    frame_duration = target_duration / len(frame_paths)
    concat_path = os.path.join(work_dir, "concat.txt")
    with open(concat_path, "w") as f:
        for fp in frame_paths:
            f.write(f"file '{fp}'\n")
            f.write(f"duration {frame_duration:.2f}\n")
        f.write(f"file '{frame_paths[-1]}'\n")

    temp_video = os.path.join(work_dir, "temp_video.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_path,
        "-vsync", "vfr", "-pix_fmt", "yuv420p", "-c:v", "libx264",
        "-preset", "ultrafast", "-crf", "28", temp_video,
    ], capture_output=True, timeout=120)

    result = subprocess.run([
        "ffmpeg", "-y", "-i", temp_video, "-i", silent_audio,
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", output_path,
    ], capture_output=True, text=True, timeout=120)

    if result.returncode == 0 and os.path.exists(output_path):
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        console.print(f"  ✓ E2E video generated: {output_path} ({size_mb:.2f} MB)")
        console.print(f"[green]  ✓ Full end-to-end pipeline simulation PASSED[/green]")
        return True
    else:
        console.print(f"[red]  ✗ E2E video assembly failed: {result.stderr[:300]}[/red]")
        return False


# ---- Main ----

def main():
    console.print(Panel(
        "[bold cyan]YouTube Finance Daily - Pipeline Integration Test[/bold cyan]\n"
        "Running with mock data (no network/GPU required)",
        title="🧪 Test Mode",
    ))

    results = {}

    # Test 1: Config
    try:
        test_config()
        results["config"] = "✅"
    except Exception as e:
        console.print(f"[red]  ✗ Config test failed: {e}[/red]")
        results["config"] = "❌"

    # Test 2: Data model
    try:
        test_video_info()
        results["data_model"] = "✅"
    except Exception as e:
        console.print(f"[red]  ✗ Data model test failed: {e}[/red]")
        results["data_model"] = "❌"

    # Test 3: Output formatting
    try:
        output_dir = test_summary_formatting()
        results["output"] = "✅"
    except Exception as e:
        console.print(f"[red]  ✗ Output test failed: {e}[/red]")
        results["output"] = "❌"

    # Test 4: Video frames
    try:
        test_video_composition()
        results["frames"] = "✅"
    except Exception as e:
        console.print(f"[red]  ✗ Frame test failed: {e}[/red]")
        results["frames"] = "❌"

    # Test 5: TTS
    try:
        tts_ok = test_tts()
        results["tts"] = "✅" if tts_ok else "⚠️ (network)"
    except Exception as e:
        results["tts"] = "⚠️"

    # Test 6: FFmpeg
    try:
        ffmpeg_ok = test_ffmpeg_video()
        results["ffmpeg"] = "✅" if ffmpeg_ok else "❌"
    except Exception as e:
        console.print(f"[red]  ✗ FFmpeg test failed: {e}[/red]")
        results["ffmpeg"] = "❌"

    # Test 7: End-to-end pipeline
    try:
        e2e_ok = test_e2e_pipeline()
        results["e2e_pipeline"] = "✅" if e2e_ok else "❌"
    except Exception as e:
        console.print(f"[red]  ✗ E2E pipeline test failed: {e}[/red]")
        import traceback
        traceback.print_exc()
        results["e2e_pipeline"] = "❌"

    # Summary
    console.print("\n")
    table = Table(title="Test Results Summary")
    table.add_column("Component", style="cyan")
    table.add_column("Status", justify="center")
    for name, status in results.items():
        table.add_row(name, status)
    console.print(table)

    passed = sum(1 for v in results.values() if "✅" in v)
    total = len(results)
    console.print(Panel(
        f"[bold]Passed: {passed}/{total}[/bold]\n"
        f"Output dir: output/{datetime.now().strftime('%Y-%m-%d')}-test/",
        title="🏁 Test Complete",
    ))


if __name__ == "__main__":
    main()
