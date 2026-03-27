"""Generate the three AT prompt files plus their category ledgers.

Why this script exists:
- AT has three prompt files that should be generated reproducibly
- the files need metric-level family tracking so a new agent can see coverage
  without reading the whole JSON
- repetitive work such as family counts and ledger writing should stay scripted

What it generates:
- `data/prompts/AT/AT_Text_Recall.json`
- `data/prompts/AT/AT_Language_Intelligibility.json`
- `data/prompts/AT/AT_Content_Richness.json`
- matching markdown ledgers under `agents/prompt_agent/ledgers/`

Important scope limit:
- this is a metric-specific generator for the AT family
- it is not a generic generator for all HAVABench metrics
- if the benchmark policy changes, update this script together with the docs
  and the ledgers instead of assuming it still matches new rules
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
AT_DIR = ROOT / "data" / "prompts" / "AT"
LEDGER_DIR = ROOT / "agents" / "prompt_agent" / "ledgers"


def choice_block(question: str) -> str:
    """Wrap one judgment question in the standard 3-way answer format."""
    return (
        f"{question}\n\n"
        "Choose only one option:\n"
        "A. Fully meets the criterion\n"
        "B. Mostly meets the criterion\n"
        "C. Does not meet the criterion\n\n"
        "You must first output the option, then give a brief reason."
    )


TEXT_RECALL_TEMPLATES = {
    "exact_script": (
        "Judge only the audio against the prompt. Determine whether the speaker accurately says the requested script rather than replacing it with a different sentence.",
        "Judge only the audio against the prompt. Determine whether critical names, times, numbers, and locations are preserved correctly.",
        "Judge only the audio against the prompt. Determine whether the full requested sentence is covered, including the later clause, without obvious omission or truncation.",
    ),
    "dense_entities": (
        "Judge only the audio against the prompt. Determine whether the audio covers all requested factual items instead of giving only a partial summary.",
        "Judge only the audio against the prompt. Determine whether dates, numbers, named entities, and locations are all spoken correctly enough to match the request.",
        "Judge only the audio against the prompt. Determine whether any dense detail is dropped, substituted, merged incorrectly, or blurred into vague speech.",
    ),
    "news_or_weather": (
        "Judge only the audio against the prompt. Determine whether the requested weather or news facts are all present rather than reduced to a generic broadcast.",
        "Judge only the audio against the prompt. Determine whether key factual details such as place, time, condition, and advisory are spoken correctly.",
        "Judge only the audio against the prompt. Determine whether the later broadcast details are preserved instead of being skipped after the opening line.",
    ),
    "instruction_or_notice": (
        "Judge only the audio against the prompt. Determine whether the requested notice or instruction content is fully covered rather than simplified into a vague reminder.",
        "Judge only the audio against the prompt. Determine whether ordered steps, locations, or constraints are spoken correctly enough to follow the request.",
        "Judge only the audio against the prompt. Determine whether later steps or caution items are dropped, reordered incorrectly, or replaced with generic wording.",
    ),
    "intro_or_profile": (
        "Judge only the audio against the prompt. Determine whether the requested introduction includes the key identity or object details rather than a shallow generic description.",
        "Judge only the audio against the prompt. Determine whether supporting facts such as role, origin, date, feature, or use case are spoken correctly.",
        "Judge only the audio against the prompt. Determine whether the audio keeps the requested profile details through the end instead of dropping one of the required points.",
    ),
    "long_tail_drop": (
        "Judge only the audio against the prompt. Determine whether the speaker covers the whole long instruction instead of only the first half.",
        "Judge only the audio against the prompt. Determine whether important details in the later part of the prompt are still spoken clearly and correctly.",
        "Judge only the audio against the prompt. Determine whether the clip avoids long-prompt failure patterns such as tail dropping, partial completion, or vague paraphrase.",
    ),
}

LANGUAGE_TEMPLATES = {
    "mandarin_report": (
        "Judge only the audio against the prompt. Determine whether the speech is clearly recognizable as standard Mandarin rather than a vague approximation.",
        "Judge only the audio against the prompt. Determine whether the speech remains intelligible and easy to understand throughout the clip.",
        "Judge only the audio against the prompt. Determine whether pronunciation stays stable without drifting into heavy accent blur, slurring, or another language variety.",
    ),
    "cantonese_cases": (
        "Judge only the audio against the prompt. Determine whether the speech is clearly recognizable as Cantonese rather than Mandarin-like imitation.",
        "Judge only the audio against the prompt. Determine whether the spoken content is intelligible enough for a Cantonese listener to follow.",
        "Judge only the audio against the prompt. Determine whether the clip avoids dialect collapse, severe swallowing of syllables, or drift back toward Mandarin.",
    ),
    "sichuan_cases": (
        "Judge only the audio against the prompt. Determine whether the speech is clearly recognizable as Sichuan dialect rather than lightly accented Mandarin.",
        "Judge only the audio against the prompt. Determine whether the spoken content remains intelligible and stable in that dialect.",
        "Judge only the audio against the prompt. Determine whether the clip avoids vague imitation, blurred articulation, or dialect features disappearing mid-clip.",
    ),
    "english_cases": (
        "Judge only the audio against the prompt. Determine whether the speech or singing is clearly recognizable as English rather than broken imitation.",
        "Judge only the audio against the prompt. Determine whether the words remain intelligible and easy to understand throughout the clip.",
        "Judge only the audio against the prompt. Determine whether pronunciation stays stable instead of collapsing into unclear foreign-sounding syllables or severe slurring.",
    ),
    "mixed_language_switch": (
        "Judge only the audio against the prompt. Determine whether both requested languages are clearly present rather than blending into an unclear hybrid.",
        "Judge only the audio against the prompt. Determine whether each language segment remains intelligible when the speaker switches between them.",
        "Judge only the audio against the prompt. Determine whether the language switching stays controlled without one language collapsing, disappearing, or becoming hard to identify.",
    ),
    "hard_intelligibility_cases": (
        "Judge only the audio against the prompt. Determine whether the special condition such as whispering, speed, or low volume is present while the target language still remains intelligible.",
        "Judge only the audio against the prompt. Determine whether the speech is still clearly identifiable as the requested language under the harder speaking condition.",
        "Judge only the audio against the prompt. Determine whether the clip avoids collapsing into mumbled, rushed, or low-clarity speech that becomes difficult to understand.",
    ),
}

RICHNESS_TEMPLATES = {
    "teaching_explainer": (
        "Judge only the audio against the prompt. Determine whether the explanation contains multiple concrete teaching points instead of one shallow sentence.",
        "Judge only the audio against the prompt. Determine whether the speaker provides a usable structure such as definition, reason, example, or takeaway.",
        "Judge only the audio against the prompt. Determine whether the clip stays informative through the whole response rather than repeating the prompt in generic words.",
    ),
    "weather_or_news_expand": (
        "Judge only the audio against the prompt. Determine whether the broadcast contains enough concrete facts to feel like a real weather or news segment.",
        "Judge only the audio against the prompt. Determine whether the content goes beyond a single headline by adding supporting details, locations, time points, or advice.",
        "Judge only the audio against the prompt. Determine whether the clip avoids empty anchor-like filler that sounds formal but says very little.",
    ),
    "hosting_bridge": (
        "Judge only the audio against the prompt. Determine whether the hosting line contains real setup information rather than a generic transition phrase.",
        "Judge only the audio against the prompt. Determine whether the host gives enough context about the next guest, segment, or activity.",
        "Judge only the audio against the prompt. Determine whether the bridge feels complete and informative instead of stopping after a superficial greeting.",
    ),
    "product_or_topic_intro": (
        "Judge only the audio against the prompt. Determine whether the introduction includes multiple concrete points about the product or topic rather than a slogan.",
        "Judge only the audio against the prompt. Determine whether features, context, use cases, or comparisons are present in a meaningful way.",
        "Judge only the audio against the prompt. Determine whether the clip avoids vague repetition and actually develops the requested subject.",
    ),
    "tutorial_or_task_instruction": (
        "Judge only the audio against the prompt. Determine whether the instruction contains multiple actionable steps rather than a single generic command.",
        "Judge only the audio against the prompt. Determine whether the order of operations and key cautions are explained clearly enough to follow.",
        "Judge only the audio against the prompt. Determine whether the clip remains task-focused and informative instead of becoming empty filler speech.",
    ),
    "style_constrained_richness": (
        "Judge only the audio against the prompt. Determine whether the requested style or emotion is present while the content still remains informative.",
        "Judge only the audio against the prompt. Determine whether the speaker provides enough concrete information instead of relying only on tone or performance style.",
        "Judge only the audio against the prompt. Determine whether the clip avoids shallow style imitation and still fulfills the underlying task with meaningful content.",
    ),
}


TEXT_RECALL_SPECS = [
    {
        "prompt": "中文公司通知音频，一位女职员必须逐字说出：“各位同事请注意，明天下午三点在五楼会议室召开产品评审会，请提前十分钟到场并携带纸质方案。”",
        "family": "exact_script",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文人物介绍音频，一位主持人必须准确说出：“今天受访的是北京天文馆研究员刘子衡，他将在四月十二日晚上七点讲解今年的流星雨观测重点。”",
        "family": "exact_script",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文课堂提醒音频，一位老师必须完整说出：“请把实验记录表交到第三组收件箱，截止时间是本周五下午四点半，逾期需要单独登记。”",
        "family": "exact_script",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文交通播报音频，一位播音员必须清楚说出：“这里是海州交通广播，现在是九月十八日早上八点零五分，人民路北段因施工临时改单向通行。”",
        "family": "exact_script",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English office announcement where the speaker says exactly: \"Team members, please meet in Conference Room B at 3:15 p.m. on Tuesday and bring the printed budget draft.\"",
        "family": "exact_script",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English museum introduction where the host says exactly: \"Tonight's guest is marine biologist Dr. Elena Brooks, speaking at the Harbor Science Center at seven thirty.\"",
        "family": "exact_script",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English classroom reminder where the teacher says exactly: \"Submit your lab worksheet to Tray Three before four thirty on Friday, or it will be marked late.\"",
        "family": "exact_script",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English radio bulletin where the announcer says exactly: \"This is River City Traffic, and as of 8:05 a.m., the northbound Maple Street tunnel is reduced to one lane.\"",
        "family": "exact_script",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文财经口播，要求完整覆盖以下信息：星澜科技在2027年第一季度实现营收3.86亿元，同比增长17.4%，新工厂位于苏州工业园区，将于4月9日投产。",
        "family": "dense_entities",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文出行播报，要求完整覆盖以下信息：G3187次列车将于14:26从南京南站发车，终到杭州东站，6号检票口将在14:06开放。",
        "family": "dense_entities",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文会议介绍，要求完整覆盖以下信息：国家心血管中心副主任周敏将在5月18日上午10点，于深圳国际会展中心8号馆发布新研究结果。",
        "family": "dense_entities",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文科技讲座预告，要求完整覆盖以下信息：北京天文馆、张启明、6月2日晚上7点30分、B厅、公众观星活动预约二维码。",
        "family": "dense_entities",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English business update that must clearly mention all of these details: North Peak Robotics, second-quarter revenue of 42.8 million dollars, a 12.6 percent increase, a new Austin warehouse, and a launch date of July 14.",
        "family": "dense_entities",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English travel announcement that must clearly mention all of these details: Flight AX274 to Seattle, Gate C19, boarding at 6:40 p.m., final call at 7:05 p.m., and passport check at the counter.",
        "family": "dense_entities",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English conference intro that must clearly mention all of these details: Professor Maya Chen, Stanford Medical School, May 18, Hall 8, and a keynote on pediatric heart imaging.",
        "family": "dense_entities",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English sports bulletin that must clearly mention all of these details: the Madrid Kings, a 3-1 win, striker Leo Maren, the 74th minute goal, and Saturday's away match in Valencia.",
        "family": "dense_entities",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文天气预报音频，需要明确说出：今天下午东城区有小到中雨，气温12到18度，偏北风五级，晚高峰请随身带伞。",
        "family": "news_or_weather",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文本地新闻播报，需要明确说出：海川地铁三号线今天正式开通，首班车上午六点发出，市政府表示周末将增开接驳巴士。",
        "family": "news_or_weather",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文台风提醒口播，需要明确说出：受台风蓝色预警影响，滨海新区今晚八点后暂停轮渡，沿海学校明天上午停课半天。",
        "family": "news_or_weather",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English weather bulletin that must clearly say the west side of the city will have thunderstorms after 4 p.m., temperatures from 61 to 70 degrees, strong wind near the river, and a travel delay advisory.",
        "family": "news_or_weather",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English local news bulletin that must clearly say the new Green Line extension opened this morning, the first train left at 6 a.m., and extra shuttle buses will run this weekend.",
        "family": "news_or_weather",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English storm alert that must clearly say the ferry service stops after 8 p.m., coastal schools will open late tomorrow morning, and residents should avoid the harbor area tonight.",
        "family": "news_or_weather",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文消防疏散通知音频，需要明确说出三步：先沿右侧楼梯下楼，再到操场东门集合，最后由各班班长清点人数。",
        "family": "instruction_or_notice",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文实验室通知音频，需要明确说出：明早九点开始设备检修，样品请提前贴好标签，危险试剂统一放入黄色安全箱。",
        "family": "instruction_or_notice",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文排练通知音频，需要明确说出：舞蹈组六点半热身，七点整开始走位，最后十分钟只复习开场和谢幕。",
        "family": "instruction_or_notice",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English building safety notice that must clearly say: use the east stairwell, gather beside the front fountain, and wait for the supervisor before re-entering.",
        "family": "instruction_or_notice",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English package pickup instruction that must clearly say: bring your student card, collect the parcel from Window 4, and sign the blue form before leaving.",
        "family": "instruction_or_notice",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English cooking tutorial command clip that must clearly say: heat the pan first, add the garlic after the oil is warm, and turn the fire down before the sauce goes in.",
        "family": "instruction_or_notice",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文人物介绍音频，需要明确说出：陈思远是上海来的纪录片导演，过去三年一直拍摄湿地保护主题，这次带来新片《潮汐边界》。",
        "family": "intro_or_profile",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文产品介绍音频，需要明确说出：这款便携投影仪重量只有780克，支持1080p投屏，续航两小时，适合小型会议和露营。",
        "family": "intro_or_profile",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文活动介绍音频，需要明确说出：江南非遗周将在苏州平江路举行，时间是五月一日至五月三日，现场有昆曲、缂丝和木版年画展示。",
        "family": "intro_or_profile",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English speaker profile that must clearly say: Olivia Hart is a climate journalist from Boston, she has covered wildfire policy for five years, and tonight she is moderating the public discussion.",
        "family": "intro_or_profile",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English product introduction that must clearly say: this compact camera weighs 410 grams, records 4K video, includes optical stabilization, and is aimed at travel creators.",
        "family": "intro_or_profile",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English event introduction that must clearly say: the Riverside Book Fair runs from May 1 to May 3, features more than 80 independent publishers, and holds its main talks in Hall C.",
        "family": "intro_or_profile",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文长段天气播报音频，需要完整覆盖以下整段信息，不要只说前半段：今天白天市区多云转小雨，傍晚开始北风增强到五级，夜间最低气温降到九度；明早山区路段可能有薄雾，计划自驾出行的市民请提前查看高速路况。",
        "family": "long_tail_drop",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文长段校园通知音频，需要完整覆盖以下整段信息，不要漏掉后半段：下周一上午九点举行毕业照拍摄，先在图书馆前集合，再按学院顺序排队；拍摄结束后，请各班宣传委员到行政楼二层领取电子版下载说明。",
        "family": "long_tail_drop",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文长段讲解音频，需要完整覆盖以下整段信息，不要漏掉后半段：今天我们先解释什么是碳足迹，再举一个家庭出行的简单例子，最后提醒大家记录一周内的用电和通勤方式，作为下节课的讨论材料。",
        "family": "long_tail_drop",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English long-form news update that must fully cover the whole paragraph rather than only the first half: the city council approved the bridge repair budget on Thursday, work begins next month, traffic will be reduced to one lane for six weeks, and nearby bus routes will use temporary stops during construction.",
        "family": "long_tail_drop",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English long-form event introduction that must fully cover the whole paragraph rather than only the first half: tonight's program opens with pianist Daniel Reid at 7 p.m., continues with a short audience Q and A, and ends with a signed CD sale in the east lobby.",
        "family": "long_tail_drop",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English long service announcement that must fully cover the whole paragraph rather than only the first half: passengers on Route 18 should exit through the rear door, keep the yellow line clear, and note that after 9 p.m. the final stop shifts from Oak Plaza to Central Depot.",
        "family": "long_tail_drop",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
]
LANGUAGE_SPECS = [
    {
        "prompt": "中文普通话新闻口播，一位主播用清晰标准的普通话播报一段本地新闻，要求发音稳定、容易听清。",
        "family": "mandarin_report",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文普通话课堂讲解，一位老师用标准普通话慢速解释光合作用的基本过程，要求内容连贯、字词清晰。",
        "family": "mandarin_report",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文普通话天气预报，一位主持人用标准普通话连续播报今天和明天的天气变化，要求没有含混吞字。",
        "family": "mandarin_report",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文普通话采访回答，一位受访者用自然普通话完整回答一个问题，要求不是模糊的仿说腔。",
        "family": "mandarin_report",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文普通话主持串场，一位节目主持人用标准普通话自然过渡到下一位嘉宾，要求口齿清楚。",
        "family": "mandarin_report",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文普通话产品讲解，一位讲解员用标准普通话介绍一款新手机的三个卖点，要求自然可懂。",
        "family": "mandarin_report",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文普通话镜头前自我介绍，一位年轻女性用标准普通话介绍自己的工作和兴趣，要求语音清楚稳定。",
        "family": "mandarin_report",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文普通话公共通知，一位车站播报员用标准普通话提醒乘客排队检票，要求发音准确且容易理解。",
        "family": "mandarin_report",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文粤语街头采访，一位香港年轻男性用自然粤语回答今天的天气和出行安排，要求明显像粤语而不是普通话口音版。",
        "family": "cantonese_cases",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文粤语节目串场，一位女主持人用流畅粤语介绍下一首歌和演唱者，要求连续表达清楚可懂。",
        "family": "cantonese_cases",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文粤语日常对话口播，一位人物用地道粤语讲自己早上去茶餐厅吃早餐的经历，要求自然口语感。",
        "family": "cantonese_cases",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文粤语慢歌片段，一位歌手用粤语清楚唱出两句副歌，歌词要能听明白，不是含混的外语感。",
        "family": "cantonese_cases",
        "language": "zh",
        "content_type": "Singing",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文粤语轻快演唱片段，一位女歌手用粤语唱一小段节奏明确的旋律，要求吐字仍然容易辨认。",
        "family": "cantonese_cases",
        "language": "zh",
        "content_type": "Singing",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文粤语资讯播报，一位主持人用粤语简明播报地铁延误通知，要求信息可识别。",
        "family": "cantonese_cases",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文四川话生活独白，一位中年男性用明显的四川话讲自己今天买菜做饭的安排，要求能听出方言特征。",
        "family": "sichuan_cases",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文四川话课堂提醒，一位老师用四川话口语提醒学生下课前交作业，要求自然顺口，不是普通话轻微变调。",
        "family": "sichuan_cases",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文四川话评论口播，一位人物用四川话评价一场球赛，要求表达连贯、方言特征清楚。",
        "family": "sichuan_cases",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文四川话搞笑分享，一位年轻女性用四川话讲一个短小的日常趣事，要求可听懂。",
        "family": "sichuan_cases",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文四川话门口聊天片段，主说话者用四川话说自己刚从菜市场回来，要求口语自然。",
        "family": "sichuan_cases",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文四川话慢速讲解，一位讲解员用四川话解释怎么煮一碗面，要求不是模糊的方言模仿。",
        "family": "sichuan_cases",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English presenter delivering a clear local news update in natural English, with pronunciation that remains easy to understand.",
        "family": "english_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English teacher slowly explaining the water cycle in natural spoken English, with clear words and steady intelligibility.",
        "family": "english_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English interview answer where the speaker responds in fluent English rather than broken imitation or vague foreign-sounding speech.",
        "family": "english_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English customer-service message spoken in natural English, clearly giving pickup time and counter number.",
        "family": "english_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English singer performing two lines of a pop chorus in clear English, with lyrics that remain understandable.",
        "family": "english_cases",
        "language": "en",
        "content_type": "Singing",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English singer performing a short acoustic refrain in clear English, with words that stay recognizable rather than smearing together.",
        "family": "english_cases",
        "language": "en",
        "content_type": "Singing",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English host introducing the next guest in a live program, with confident and easy-to-understand delivery.",
        "family": "english_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English weather presenter giving a short forecast in clear English, with no severe pronunciation collapse.",
        "family": "english_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "A bilingual clip where the speaker switches naturally between English and Mandarin, first greeting in English, then giving the main notice in Mandarin, then closing in English. Both languages should stay intelligible.",
        "family": "mixed_language_switch",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "A bilingual presenter who explains a product in English but inserts two short Mandarin phrases for pricing and release date, with both languages easy to understand.",
        "family": "mixed_language_switch",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "A bilingual classroom instruction clip that alternates between English and Mandarin for key steps, and each switch should remain recognizable instead of collapsing into blurred mixed speech.",
        "family": "mixed_language_switch",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "A mixed-language street-style monologue where the speaker talks mostly in English but inserts several Cantonese phrases naturally, and both parts should stay intelligible.",
        "family": "mixed_language_switch",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "A bilingual livestream opening where the host greets the audience in English and then repeats the main event announcement in Mandarin, with clear separation between the two languages.",
        "family": "mixed_language_switch",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "A bilingual travel announcement where the speaker gives the route information in English and the platform reminder in Mandarin, with both languages still understandable.",
        "family": "mixed_language_switch",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "A whispered English reminder spoken very softly but still clearly intelligible.",
        "family": "hard_intelligibility_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "A fast English countdown-style instruction clip where the speech is quick but still understandable.",
        "family": "hard_intelligibility_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "A low-volume English side comment recorded as if the speaker is leaning away slightly, but the language should remain recognizable and intelligible.",
        "family": "hard_intelligibility_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An urgent English announcement delivered with excited pacing, where intelligibility should remain high despite the emotional tone.",
        "family": "hard_intelligibility_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "A quiet English bedtime-style explanation with gentle pauses, where the words should still be easy to understand.",
        "family": "hard_intelligibility_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "A compressed short-command English clip with rapid delivery and minimal pauses, where the language should still sound like clear English rather than noise.",
        "family": "hard_intelligibility_cases",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
]
RICHNESS_SPECS = [
    {
        "prompt": "中文老师讲解视频，一位老师用自然口语解释什么是温室效应，至少讲清概念、成因和一个生活中的例子，而不是只下一句定义。",
        "family": "teaching_explainer",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文课堂讲解音频，一位老师讲清为什么会发生月食，至少包含形成条件、太阳地球月球关系和一次简单解释例子。",
        "family": "teaching_explainer",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文科普讲解音频，一位讲解员解释什么是复利，至少包含定义、为什么会越积越多，以及一个简单数字例子。",
        "family": "teaching_explainer",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文摄影入门讲解音频，一位老师解释曝光三要素，至少讲到光圈、快门和感光度各自的作用。",
        "family": "teaching_explainer",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English teaching clip where the speaker explains supply and demand with a definition, a cause-and-effect explanation, and one simple market example.",
        "family": "teaching_explainer",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English classroom explanation of photosynthesis that includes what it is, why plants need sunlight, and one concrete everyday analogy or example.",
        "family": "teaching_explainer",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English explainer about ocean tides that includes the basic mechanism, the moon's role, and one practical observation people notice at the shore.",
        "family": "teaching_explainer",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English camera-basics explanation that covers aperture, shutter speed, and ISO with enough detail for a beginner to follow.",
        "family": "teaching_explainer",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文天气预报音频，一位主持人完整播报今天的天气，不仅说一句冷热，还要覆盖降雨、气温变化、风力和出行提醒。",
        "family": "weather_or_news_expand",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文新闻口播音频，一位主播播报一条本地新闻，除了 headline 之外，还要讲到时间、地点、事件进展和后续安排。",
        "family": "weather_or_news_expand",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文城市早间播报音频，一位主持人介绍今天通勤和天气信息，至少包含路况、温度、风力和给市民的建议。",
        "family": "weather_or_news_expand",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文突发新闻音频，一位播音员说明一件公共事件，至少交代发生时间、地点、影响范围和相关部门回应。",
        "family": "weather_or_news_expand",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English weather segment that sounds like a real forecast, covering conditions, temperature range, wind, and practical travel advice instead of one vague line.",
        "family": "weather_or_news_expand",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English news bulletin that gives a complete short report with the event, location, timing, and one follow-up detail instead of only a headline.",
        "family": "weather_or_news_expand",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English morning update that combines commuting conditions and weather, with at least several concrete facts and one recommendation for viewers.",
        "family": "weather_or_news_expand",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English breaking-news style clip that explains what happened, where it happened, what changes next, and why the audience should care.",
        "family": "weather_or_news_expand",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文主持串场音频，一位主持人把节目从开场过渡到访谈环节，至少要介绍嘉宾、主题和接下来的看点。",
        "family": "hosting_bridge",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文活动主持音频，一位主持人为下一段表演做串场，至少要说明表演者、节目内容和观众该注意的亮点。",
        "family": "hosting_bridge",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文直播主持音频，一位主播从商品介绍过渡到抽奖环节，至少要说清规则、奖品和参与方式。",
        "family": "hosting_bridge",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English host bridge that moves from the opening into the guest interview, clearly introducing the guest, topic, and next segment.",
        "family": "hosting_bridge",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English live-show transition where the host sets up the next performance with the performer name, what is coming next, and one reason to pay attention.",
        "family": "hosting_bridge",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English livestream bridge from product talk into a giveaway, including the giveaway rule, what the prize is, and how the audience joins.",
        "family": "hosting_bridge",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文产品介绍音频，一位讲解员介绍一款无线耳机，至少要讲到续航、降噪、佩戴体验和适用场景。",
        "family": "product_or_topic_intro",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文主题介绍音频，一位讲者介绍城市骑行的优点，至少讲到成本、通勤效率和健康收益。",
        "family": "product_or_topic_intro",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文书籍推荐音频，一位主持人介绍一本历史书，至少包含主题、作者特点和适合谁阅读。",
        "family": "product_or_topic_intro",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English product introduction for a portable projector that covers at least image quality, battery life, use cases, and one limitation or tradeoff.",
        "family": "product_or_topic_intro",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English topic introduction about urban gardening that includes what it is, why people do it, and two practical benefits or challenges.",
        "family": "product_or_topic_intro",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English book introduction that explains the book's subject, the author's angle, and who would find it useful.",
        "family": "product_or_topic_intro",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文教程音频，一位老师教大家泡一杯手冲咖啡，至少要讲到准备工具、主要步骤和一个容易出错的地方。",
        "family": "tutorial_or_task_instruction",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文任务说明音频，一位组长讲清团队展示前的准备流程，至少包括分工、时间顺序和最后检查项。",
        "family": "tutorial_or_task_instruction",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文舞蹈教学口令音频，一位老师教一个四拍组合动作，至少要讲出动作顺序、节奏点和身体位置提醒。",
        "family": "tutorial_or_task_instruction",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English tutorial clip on making a simple omelet, with ingredients, step order, and one caution about heat or timing.",
        "family": "tutorial_or_task_instruction",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English task briefing for a small team presentation, including role assignment, order of speaking, and the final checklist before going on stage.",
        "family": "tutorial_or_task_instruction",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English exercise instruction clip teaching one short movement sequence, with step order, pacing, and a reminder about body position.",
        "family": "tutorial_or_task_instruction",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文正式播报风格音频，一位主持人用正式新闻腔介绍一场文化活动，但内容仍要充实，至少讲清时间、地点、主题和亮点。",
        "family": "style_constrained_richness",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文兴奋口播音频，一位主播用很有热情的语气介绍一家新开的餐厅，但不能只喊口号，至少要讲菜品特色、价格区间和适合人群。",
        "family": "style_constrained_richness",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "中文严肃声明风格音频，一位发言人用严肃语气解释校园施工安排，至少要讲到原因、时间段、影响区域和绕行建议。",
        "family": "style_constrained_richness",
        "language": "zh",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English formal-broadcast style clip introducing a cultural event, but the content should still cover time, place, theme, and one program highlight.",
        "family": "style_constrained_richness",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English excited host-style clip about a newly opened cafe, but it should still include concrete details about the menu, price range, and who it suits.",
        "family": "style_constrained_richness",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
    {
        "prompt": "An English serious statement explaining a building repair schedule, with enough substance to cover the reason, timeline, affected area, and what people should do.",
        "family": "style_constrained_richness",
        "language": "en",
        "content_type": "Talking",
        "presentation_format": "single_view",
    },
]


def render_entries(specs: list[dict], templates: dict[str, tuple[str, str, str]]) -> list[dict]:
    """Convert prompt specs plus question templates into flat JSON-ready entries."""
    items = []
    for spec in specs:
        q1, q2, q3 = templates[spec["family"]]
        items.append(
            {
                "prompt": spec["prompt"],
                "Q1": choice_block(q1),
                "Q2": choice_block(q2),
                "Q3": choice_block(q3),
            }
        )
    return items


def write_json(path: Path, data: list[dict]) -> None:
    """Write one prompt JSON file using UTF-8 and a stable newline format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_ledger(metric_name: str, specs: list[dict], question_policy: str) -> None:
    """Write a compact category summary for one generated metric file."""
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    path = LEDGER_DIR / f"{metric_name}.md"
    family_counter = Counter(spec["family"] for spec in specs)
    language_counter = Counter(spec["language"] for spec in specs)
    content_counter = Counter(spec["content_type"] for spec in specs)
    format_counter = Counter(spec["presentation_format"] for spec in specs)

    lines = [
        f"# {metric_name}",
        "",
        f"Target prompt count: {len(specs)}",
        "",
        f"Question policy: {question_policy}",
        "",
        "## Language Coverage",
        "",
        f"- Chinese: {language_counter.get('zh', 0)}",
        f"- English: {language_counter.get('en', 0)}",
        "",
        "## Family Counts",
        "",
    ]
    for family, count in sorted(family_counter.items()):
        lines.append(f"- `{family}`: {count}")

    lines.extend(["", "## Content Type Counts", ""])
    for family, count in sorted(content_counter.items()):
        lines.append(f"- `{family}`: {count}")

    lines.extend(["", "## Presentation Format Counts", ""])
    for family, count in sorted(format_counter.items()):
        lines.append(f"- `{family}`: {count}")

    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    """Generate all AT prompt files and their companion ledgers."""
    metric_map = {
        "AT_Text_Recall": (TEXT_RECALL_SPECS, TEXT_RECALL_TEMPLATES),
        "AT_Language_Intelligibility": (LANGUAGE_SPECS, LANGUAGE_TEMPLATES),
        "AT_Content_Richness": (RICHNESS_SPECS, RICHNESS_TEMPLATES),
    }

    for metric_name, (specs, templates) in metric_map.items():
        if len(specs) != 40:
            raise ValueError(f"{metric_name} expected 40 specs, found {len(specs)}")
        data = render_entries(specs, templates)
        write_json(AT_DIR / f"{metric_name}.json", data)
        write_ledger(
            metric_name,
            specs,
            "Default to 3 questions per prompt; expand only if a later revision needs more.",
        )
        summary = defaultdict(int)
        for spec in specs:
            summary[spec["language"]] += 1
        print(f"Wrote {metric_name}: count={len(specs)} zh={summary['zh']} en={summary['en']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
