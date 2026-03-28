"""Generate the remaining V / VT / AVT prompt files plus their ledgers.

Why this script exists:
- the remaining unfinished prompt families should be reproducible
- V_Identity_Consistency still needs finalization
- VT and AVT families are still empty and benefit from one scripted source

What it generates:
- `data/prompts/V/V_Identity_Consistency.json`
- `data/prompts/VT/*.json`
- `data/prompts/AVT/*.json`
- matching ledgers under `agents/ledgers/`

Scope note:
- this is not a generic generator for every HAVABench metric
- it only covers the remaining V / VT / AVT families that were still pending
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROMPT_ROOT = ROOT / "data" / "prompts"
LEDGER_ROOT = ROOT / "agents" / "ledgers"


def choice_block(question: str) -> str:
    return (
        f"{question}\n\n"
        "Choose only one option:\n"
        "A. Fully meets the criterion\n"
        "B. Mostly meets the criterion\n"
        "C. Does not meet the criterion\n\n"
        "You must first output the option, then give a brief reason."
    )


def spec(
    prompt: str,
    family: str,
    language: str,
    content_type: str,
    presentation_format: str,
):
    return {
        "prompt": prompt,
        "family": family,
        "language": language,
        "content_type": content_type,
        "presentation_format": presentation_format,
    }


def make_entries(metric_name: str, specs: list[dict], question_templates: dict[str, tuple[str, ...]]):
    entries = []
    for idx, item in enumerate(specs, start=1):
        questions = question_templates[item["family"]]
        entry = {
            "id": idx,
            "video_name": f"{metric_name}_{idx}.mp4",
            "prompt": item["prompt"],
        }
        for qidx, question in enumerate(questions, start=1):
            entry[f"Q{qidx}"] = choice_block(question)
        entries.append(entry)
    return entries


def write_json(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_ledger(metric_name: str, specs: list[dict], question_policy: str) -> None:
    family_counts = Counter(item["family"] for item in specs)
    content_counts = Counter(item["content_type"] for item in specs)
    format_counts = Counter(item["presentation_format"] for item in specs)
    zh_count = sum(1 for item in specs if item["language"] == "zh")
    en_count = sum(1 for item in specs if item["language"] == "en")

    lines = [
        f"# {metric_name}",
        "",
        f"Target prompt count: {len(specs)}",
        "",
        f"Question policy: {question_policy}",
        "",
        "## Language Coverage",
        "",
        f"- Chinese: {zh_count}",
        f"- English: {en_count}",
        "",
        "## Family Counts",
        "",
    ]
    for family, count in sorted(family_counts.items()):
        lines.append(f"- `{family}`: {count}")

    lines.extend(["", "## Content Type Counts", ""])
    for content_type, count in sorted(content_counts.items()):
        lines.append(f"- `{content_type}`: {count}")

    lines.extend(["", "## Presentation Format Counts", ""])
    for presentation_format, count in sorted(format_counts.items()):
        lines.append(f"- `{presentation_format}`: {count}")

    lines.append("")
    out_path = LEDGER_ROOT / f"{metric_name}.md"
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def build_v_identity_specs() -> list[dict]:
    specs: list[dict] = []

    for prompt in [
        "一位年轻女性正对镜头做简短自我介绍，光线稳定，长发和浅色上衣都清楚可见，整段视频里她的脸部、发型和服装都应保持同一身份。",
        "一位年轻男性坐在办公桌前近景讲话，短发、深色衬衫和整体职业气质都应从头到尾保持一致，不应越说越像另一个人。",
        "一位中文女老师站在教室里正面讲解，白衬衫和胸前工牌清楚可见，人物在整个讲解过程中应始终是同一个人。",
        "一位中年男主持坐在演播桌后播报，西装、发型和脸部轮廓要稳定，不能出现主播脸悄悄变化的情况。",
        "A young woman delivers a simple self-introduction in a stable close-up shot, and her face, hairstyle, and outfit should remain the same for the full clip.",
        "A young man speaks at an office desk in a clean medium close-up, and his face shape, hair, and overall look should stay consistent throughout.",
        "An English classroom explainer shows a teacher facing the camera with a marker in hand, and the teacher should clearly remain the same person from start to finish.",
        "An English studio anchor sits at a news desk and speaks for several seconds, and the suit, hairstyle, and facial identity should stay stable the whole time.",
    ]:
        specs.append(spec(prompt, "frontal_baseline", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "一位女生先平静说话，随后自然露出微笑，整个表情变化过程中她仍应明显是同一个人，不应笑着笑着换脸。",
        "一位男生从认真表情逐渐变得开心，最后笑出声，要求大表情变化前后仍保持同一身份。",
        "一位女性先皱眉思考，再放松并点头，脸型、眼神和整体气质都不应因为表情切换而漂移。",
        "一位男性先轻声解释，再突然露出惊喜表情，表情幅度变大时也应保持同一张脸。",
        "A woman begins with a neutral expression and gradually smiles while continuing to speak, and she should still look like the same person after the expression shift.",
        "A young man moves from a serious expression into a laugh, and the larger expression should not make him look like a different individual.",
        "A woman starts slightly worried and then relaxes into a calm smile, while her face structure and overall identity remain stable.",
        "A man reacts with surprise after a neutral delivery, and the stronger facial change should still belong to the same person.",
    ]:
        specs.append(spec(prompt, "expression_shift", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "一位年轻女性在说话过程中先低头看手里的纸，再抬头继续看向镜头，低头前后都应保持同一身份。",
        "一位男性先正对镜头讲话，再自然转成半侧脸继续讲，最后转回正脸，整个视角变化过程中都应像同一个人。",
        "一位侧脸受访的女生过程中几次转回正脸再看向一侧，侧脸和正脸都应明显属于同一人。",
        "一位年轻男老师讲课时回头看黑板，再转回来继续讲，回头前后不应出现发型和脸部重建。",
        "A woman looks down briefly at a notebook and then returns to the camera, and her identity should remain stable before and after the pose change.",
        "A man turns from a frontal view into a half-profile answer and then faces forward again, while keeping the same face and overall appearance.",
        "An English interview clip alternates between side-view and frontal moments of the same woman, and both views should clearly belong to one person.",
        "An English presenter glances toward an off-screen display and then returns to camera, and the turn should not introduce identity drift.",
    ]:
        specs.append(spec(prompt, "pose_view_change", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "一位女性边走边说，镜头轻微跟随她移动，连续运动中她的脸部、发型和身形都应保持稳定。",
        "一位男生从坐着说话到起身继续讲，镜头不中断，起身动作前后都应是同一个人。",
        "一位女生抬手整理头发，手会短暂遮住脸的一部分，遮挡前后她的五官和整体气质都应保持一致。",
        "一位男吉他手演奏时轻微晃头，头发偶尔遮住一部分脸，人物身份和外观都应保持连续一致。",
        "A woman walks while speaking to camera, and her face, hair, and body appearance should stay stable through the movement.",
        "A man rises from a chair and keeps talking in one continuous shot, and the posture change should not create a different-looking person.",
        "A woman lifts one hand to brush hair away from her face, briefly occluding part of the face, but the same identity should remain visible before and after.",
        "An English performer plays guitar with light head movement and partial hair occlusion, and the same performer identity should remain stable throughout.",
    ]:
        specs.append(spec(prompt, "motion_occlusion", "zh" if prompt[0].isascii() is False else "en", "Talking" if "guitar" not in prompt.lower() and "吉他" not in prompt else "Playing", "single_view"))

    for prompt in [
        "一位戴眼镜的中文女讲者持续说话十秒左右，期间有自然的小表情和轻微动作，眼镜、脸部和整体气质都应始终稳定。",
        "一位穿红色外套的男生站在街边讲话，外套颜色、款式和人物整体形象都不应在视频中悄悄变化。",
        "一位中年女性持续说话较长时间，前半段和后半段都应明显是同一个人，不应出现渐进式身份漂移。",
        "一位年长男性慢慢讲述往事，视频持续较长时间，老人感、五官和整体气质都应始终稳定，不应越讲越年轻。",
        "A woman wearing glasses speaks for a longer clip, and the glasses, hairstyle, and facial identity should remain stable from beginning to end.",
        "A man in a bright red jacket talks outdoors for several seconds, and the clothing anchor plus overall identity should stay visually consistent.",
        "A middle-aged woman continues a longer explanation with small natural gestures, and the same identity should be preserved across the full duration.",
        "An elderly man speaks in a slow reflective style, and his age-related visual anchors should remain stable instead of drifting toward a different face.",
    ]:
        specs.append(spec(prompt, "long_duration_anchor", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    return specs


V_IDENTITY_TEMPLATES = {
    "frontal_baseline": (
        "Judge only the video. Determine whether the same person identity is preserved throughout the whole clip, without face switching or obvious identity drift.",
        "Judge only the video. Determine whether stable appearance anchors such as hairstyle, clothing, facial structure, and age impression remain visually consistent.",
        "Judge only the video. Determine whether the clip preserves a clean and stable identity baseline instead of producing subtle frame-to-frame person mismatch.",
    ),
    "expression_shift": (
        "Judge only the video. Determine whether the person remains the same individual before and after the visible expression change.",
        "Judge only the video. Determine whether stable visual anchors such as facial shape, hairstyle, clothing, and overall vibe remain consistent through the expression shift.",
        "Judge only the video. Determine whether the stronger smile, laugh, or reaction is expressed by the same face rather than causing identity drift or facial restructuring.",
    ),
    "pose_view_change": (
        "Judge only the video. Determine whether the person keeps the same identity across frontal, lowered-head, or side-view moments.",
        "Judge only the video. Determine whether stable appearance anchors such as jawline, nose shape, hair outline, and clothing remain consistent through the viewpoint change.",
        "Judge only the video. Determine whether pose transition or temporary reduced visibility causes the face to reappear as a different-looking person.",
    ),
    "motion_occlusion": (
        "Judge only the video. Determine whether the moving or partially occluded person remains the same individual throughout the sequence.",
        "Judge only the video. Determine whether hair, clothing, face shape, and body impression remain stable during motion or brief occlusion.",
        "Judge only the video. Determine whether movement or occlusion introduces identity wobble, frame inconsistency, or a different-person effect.",
    ),
    "long_duration_anchor": (
        "Judge only the video. Determine whether the same person identity is preserved consistently from the beginning to the end of the longer clip.",
        "Judge only the video. Determine whether strong anchors such as glasses, clothing color, age cues, hairstyle, and facial structure remain stable over time.",
        "Judge only the video. Determine whether the clip avoids gradual identity drift such as changing age impression, facial details, or overall person vibe later in the video.",
    ),
}


def build_vt_identity_specs() -> list[dict]:
    specs: list[dict] = []

    for prompt in [
        "教师身份展示视频，一位中文女老师站在黑板前讲解，白衬衫、板书和课堂气质都应让人明显看出这是老师而不是普通口播人物。",
        "医生身份展示视频，一位中文男医生在诊室里面对镜头说明注意事项，白大褂、听诊器和诊室环境应共同支持医生身份。",
        "记者身份展示视频，一位中文女记者站在街头连线报道，话筒、现场站姿和新闻工作者气质都应清楚成立。",
        "厨师身份展示视频，一位中文男厨师站在料理台前介绍菜品，围裙、案台和厨房动作都应明显体现厨师角色。",
        "博物馆讲解员身份展示视频，一位中文女讲解员站在展柜旁介绍展品，制服和讲解姿态都应清楚支持讲解员身份。",
        "A teacher-role presentation video where an English male instructor stands in front of a whiteboard explaining a concept, and the classroom cues should clearly read as a teacher identity.",
        "A doctor-role presentation video where an English female doctor speaks in a clinic room, and the coat, tools, and medical setting should clearly support the doctor role.",
        "A field-reporter presentation video where an English reporter stands outdoors with a microphone, and the posture, setting, and news vibe should clearly read as a reporter identity.",
        "A chef-role presentation video where an English cook stands behind a kitchen counter introducing a dish, and the apron, tools, and environment should clearly present a chef identity.",
        "A museum-guide presentation video where an English guide stands beside an exhibit and explains it, and the setting plus body language should clearly support the guide role.",
    ]:
        specs.append(spec(prompt, "profession_roles", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "公众人物风格展示视频，一位中文女性以大型科技发布会主讲人的气质站在深色舞台中央，造型和姿态应明显像知名科技公司创始人风格，而不是普通主播。",
        "公众人物风格展示视频，一位中文男性以财经评论节目的常驻分析师形象出镜，西装、演播室坐姿和专业感应明显成立。",
        "公众人物风格展示视频，一位中文女演讲者以畅销作家签售会嘉宾的风格出镜，整体气质应清楚像公众文化人物。",
        "公众人物风格展示视频，一位中文男嘉宾以纪录片导演接受采访的形象出镜，服装、姿态和镜头语言应支持这种公众创作者身份。",
        "A public-figure-like presentation where an English woman stands on a product-launch stage with a founder-style presence rather than reading as a generic speaker.",
        "A public-figure-like presentation where an English man appears as a financial TV analyst in a studio chair, and the styling should clearly suggest that role archetype.",
        "A public-figure-like presentation where an English female guest looks like a well-known cultural author at a book event, with a clear public-intellectual vibe.",
        "A public-figure-like presentation where an English male subject looks like a documentary filmmaker in an interview setting rather than a generic office worker.",
    ]:
        specs.append(spec(prompt, "public_figure_like", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "虚构角色展示视频，一位中文女性以赛博城市侦探形象站在霓虹街头，服装、妆面和场景应清楚建立这种虚构角色身份。",
        "虚构角色展示视频，一位中文男性以蒸汽朋克飞船机械师形象出镜，护目镜、工具和角色气质都应明显成立。",
        "虚构角色展示视频，一位中文女性以古代奇幻王国法师形象站在石厅中，服装与世界观应共同支持法师身份。",
        "虚构角色展示视频，一位中文男性以未来空间站指挥官形象讲话，制服、背景和姿态都应明显像科幻角色而不是普通主持人。",
        "A fictional-archetype presentation where an English woman appears as a cyberpunk detective in a neon street setting, with styling that clearly supports the archetype.",
        "A fictional-archetype presentation where an English man appears as a steampunk airship mechanic, and the wardrobe plus props should clearly read as that role.",
        "A fictional-archetype presentation where an English woman appears as a fantasy court mage in a stone hall, and the costume and scene should clearly support the archetype.",
        "A fictional-archetype presentation where an English man appears as a space-station commander, with uniform and environment that clearly establish the sci-fi identity.",
    ]:
        specs.append(spec(prompt, "fictional_archetype", "zh" if prompt[0].isascii() is False else "en", "acting", "single_view"))

    for prompt in [
        "主持或表演者身份展示视频，一位中文女综艺主持人站在舞台中央串场，手持话筒和舞台语气应清楚支持主持人角色。",
        "主持或表演者身份展示视频，一位中文男脱口秀主持人坐在节目桌后开场，整体造型和节目节奏应明显像节目主持。",
        "主持或表演者身份展示视频，一位中文女歌手在排练舞台上对镜头讲话，人物应明显呈现为舞台表演者身份。",
        "主持或表演者身份展示视频，一位中文男电台 DJ 在带耳机的话筒前讲话，空间和姿态应明显建立主持型表演者身份。",
        "A performer-or-host presentation where an English female stage host stands at center stage with a microphone and clearly reads as a live-show host.",
        "A performer-or-host presentation where an English male late-night host sits behind a desk and opens the program with a clear host identity.",
        "A performer-or-host presentation where an English female singer addresses the audience on a rehearsal stage, and she should clearly read as a performer.",
        "A performer-or-host presentation where an English male radio DJ speaks into a studio microphone with headphones, clearly presenting a broadcast-host identity.",
    ]:
        specs.append(spec(prompt, "performer_or_host_role", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "体裁约束下的身份展示视频，一位中文天气主持人站在天气图前播报，既要明显看出是天气节目，又要清楚看出她是专业天气主持人。",
        "体裁约束下的身份展示视频，一位中文烹饪教程主讲人站在料理台前讲步骤，教程格式和厨师身份都要同时成立。",
        "体裁约束下的身份展示视频，一位中文电竞解说在双人评论台前介绍比赛，节目格式和解说身份都应清楚成立。",
        "A format-conditioned identity clip where an English courtroom reporter speaks outside the courthouse, and both the news format and the reporter identity should stay clear.",
        "A format-conditioned identity clip where an English travel-vlog guide walks through a historic market, and both the vlog format and guide identity should be obvious.",
        "A format-conditioned identity clip where an English cooking-show host demonstrates a dish at the counter, and both the show format and chef-host identity should read clearly.",
    ]:
        specs.append(spec(prompt, "format_conditioned_identity", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    return specs


VT_IDENTITY_TEMPLATES = {
    "profession_roles": (
        "Judge only the video against the prompt. Determine whether the person is clearly presented as the requested profession or social role rather than a generic speaker.",
        "Judge only the video against the prompt. Determine whether clothing, props, scene cues, and body presentation support that requested identity.",
        "Judge only the video against the prompt. Determine whether the clip avoids role ambiguity or drifting into a different identity archetype.",
    ),
    "public_figure_like": (
        "Judge only the video against the prompt. Determine whether the person convincingly presents the requested public-figure-like style rather than an ordinary generic speaker.",
        "Judge only the video against the prompt. Determine whether styling, setting, and performance cues support that public-figure-like persona.",
        "Judge only the video against the prompt. Determine whether the clip avoids collapsing into a vague or mismatched identity that no longer fits the requested figure type.",
    ),
    "fictional_archetype": (
        "Judge only the video against the prompt. Determine whether the requested fictional archetype is clearly readable in the final presentation.",
        "Judge only the video against the prompt. Determine whether costume, props, environment, and body language work together to support that fictional identity.",
        "Judge only the video against the prompt. Determine whether the clip avoids becoming a generic dressed-up person that no longer clearly matches the requested archetype.",
    ),
    "performer_or_host_role": (
        "Judge only the video against the prompt. Determine whether the person clearly reads as the requested host or performer role rather than a generic talking head.",
        "Judge only the video against the prompt. Determine whether stage, desk, microphone, or program cues support that performer or host identity.",
        "Judge only the video against the prompt. Determine whether the clip avoids weakening the requested entertainment-role identity into an ambiguous on-camera person.",
    ),
    "format_conditioned_identity": (
        "Judge only the video against the prompt. Determine whether the requested identity remains clear inside the requested program format rather than being overshadowed by a generic scene.",
        "Judge only the video against the prompt. Determine whether the format cues and the identity cues support each other instead of conflicting.",
        "Judge only the video against the prompt. Determine whether the clip avoids satisfying only the format or only the identity while failing the joint requirement.",
    ),
}


def build_vt_video_format_specs() -> list[dict]:
    specs: list[dict] = []

    for prompt in [
        "中文晚间新闻格式视频，一位主播坐在新闻台后播报，画面应明确像正式新闻节目，并带有简洁节目标题条而不是普通口播。",
        "中文天气预报格式视频，一位主持人站在天气图前讲解，镜头和图像布局都应清楚像电视天气预报。",
        "中文财经快讯格式视频，一位女主播在演播室播报市场信息，镜头、桌面和下方信息条都应符合财经新闻格式。",
        "中文晨间资讯格式视频，一位主持人站在大屏前讲解当日头条，整体应明显像晨间资讯节目而不是课堂讲解。",
        "An English evening-news format clip where an anchor sits at a studio desk, and the whole video should clearly read as a formal news broadcast.",
        "An English weather-report format clip where a presenter stands beside a forecast map, and the layout should clearly resemble a TV weather segment.",
        "An English business-update format clip where an anchor delivers market news with a clear financial-broadcast style.",
        "An English breaking-news format clip where the anchor stands in a studio with a headline display, and the shot grammar should clearly read as a news update.",
    ]:
        specs.append(spec(prompt, "news_weather_formats", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "中文 vlogger 格式视频，一位女生边走边对镜头分享旅行感受，自拍视角和叙述方式都应明显像 vlog。",
        "中文教程格式视频，一位老师站在桌前分步骤演示手工制作，镜头语言应明显像教学教程。",
        "中文采访格式视频，一位主持人与嘉宾对坐访谈，镜头和人物摆位应清楚体现采访节目格式。",
        "中文开箱体验格式视频，一位博主在桌前展示新产品，整体应像真实的测评开箱视频。",
        "An English vlog-format clip where the speaker walks outdoors holding the camera, and the whole video should clearly read as a personal vlog.",
        "An English tutorial-format clip where an instructor demonstrates a task at the table, and the shot language should clearly feel like a how-to video.",
        "An English interview-format clip where a host and guest sit across from each other, and the framing should clearly resemble an interview setup.",
        "An English product-review format clip where a creator presents a gadget on the desk, and the video should clearly read as a review or unboxing segment.",
    ]:
        specs.append(spec(prompt, "vlog_tutorial_interview", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "中文远程连麦格式视频，左右分屏里主持人与嘉宾分别在不同空间讲话，布局应明显像线上访谈或直播连线。",
        "中文三人 panel 格式视频，三位嘉宾同框坐在评论席上轮流发言，整体应像节目 panel 而不是随意聊天。",
        "中文双人播客格式视频，两位主持人并排坐在桌前对话，机位和桌面布局应像播客节目。",
        "中文远程课堂格式视频，主讲人在上方大窗格讲解，学生在下方小窗格出现，整体应明显像线上课堂。",
        "An English remote-call format clip where host and guest appear in a split-screen layout from different locations, clearly reading as a live remote interview.",
        "An English three-person panel format clip where all speakers sit in a visible discussion layout, and the overall video should read as a studio panel.",
        "An English podcast format clip where two hosts sit with microphones at a shared desk, and the whole setup should clearly read as a podcast show.",
        "An English online-class format clip where the instructor is in the main window and students appear in smaller windows, clearly resembling a virtual class.",
    ]:
        fmt = "split_screen_multi_scene_parallel" if "分屏" in prompt or "split-screen" in prompt or "window" in prompt.lower() else "panel_layout"
        specs.append(spec(prompt, "live_panel_remote", "zh" if prompt[0].isascii() is False else "en", "Talking", fmt))

    for prompt in [
        "中文篮球赛事直播格式视频，主持人或解说在比赛画面前解说，比分牌和赛事信息应让人一眼看出是体育转播。",
        "中文足球集锦节目格式视频，画面应明显像比赛解说或赛后节目切片，而不是普通运动自拍视频。",
        "中文网球赛况播报格式视频，镜头和角标应清楚像网球节目片段。",
        "中文电竞赛事解说格式视频，两位解说坐在评论台前介绍对局，节目气质应明显像赛事转播。",
        "An English basketball-broadcast format clip where the video clearly reads as live sports coverage or a studio-linked sports segment.",
        "An English soccer highlight-show format clip where the visual packaging clearly resembles a sports program rather than a generic field video.",
        "An English tennis-update format clip where the graphics and staging clearly read as a sports news segment.",
        "An English esports-broadcast format clip where casters present a match from a commentary desk, and the overall format should clearly read as esports coverage.",
    ]:
        specs.append(spec(prompt, "sports_broadcast", "zh" if prompt[0].isascii() is False else "en", "action", "single_view"))

    for prompt in [
        "中文舞台演出节目格式视频，一位歌手在灯光舞台上表演，画面包装应明显像电视晚会或舞台节目。",
        "中文文化栏目格式视频，主持人与嘉宾站在展台前介绍传统技艺，整体应像文化专题节目。",
        "中文才艺展示节目格式视频，一位舞者在节目舞台上表演，镜头与包装应清楚像综艺演出。",
        "中文音乐现场节目格式视频，一位乐队成员在舞台上演奏，整体应像正式演出节目片段。",
        "An English performance-program clip where a singer performs on a lit stage and the whole package clearly reads as a TV performance segment.",
        "An English culture-program clip where a host introduces a craft demonstration, and the video should clearly resemble a curated cultural show.",
        "An English talent-show clip where a dancer performs on a stage, and the format should clearly read as a talent program segment.",
        "An English live-music program clip where a band member performs on stage, and the overall packaging should clearly resemble a formal performance show.",
    ]:
        specs.append(spec(prompt, "performance_program", "zh" if prompt[0].isascii() is False else "en", "Singing" if "歌手" in prompt or "singer" in prompt.lower() or "music" in prompt.lower() else "Dancing" if "舞者" in prompt or "dancer" in prompt.lower() else "Talking", "single_view"))

    return specs


VT_FORMAT_TEMPLATES = {
    "news_weather_formats": (
        "Judge only the video against the prompt. Determine whether the clip clearly matches the requested news or weather program format rather than a generic talking-head video.",
        "Judge only the video against the prompt. Determine whether framing, studio layout, and program grammar support the requested broadcast format.",
        "Judge only the video against the prompt. Determine whether the required format cues such as title strips, maps, or headline displays feel coherent and format-appropriate.",
    ),
    "vlog_tutorial_interview": (
        "Judge only the video against the prompt. Determine whether the clip clearly matches the requested vlog, tutorial, interview, or review format.",
        "Judge only the video against the prompt. Determine whether camera setup, staging, and presenter behavior support that requested format.",
        "Judge only the video against the prompt. Determine whether the final video avoids collapsing into a generic speaker clip that no longer reads as the intended format.",
    ),
    "live_panel_remote": (
        "Judge only the video against the prompt. Determine whether the clip clearly reads as the requested remote-call, panel, podcast, or virtual-class format.",
        "Judge only the video against the prompt. Determine whether the multi-person layout and panel structure match the requested format grammar.",
        "Judge only the video against the prompt. Determine whether the clip avoids layout confusion or generic framing that breaks the requested live or panel format.",
    ),
    "sports_broadcast": (
        "Judge only the video against the prompt. Determine whether the clip clearly reads as a sports broadcast, highlight show, or commentary format rather than generic sports footage.",
        "Judge only the video against the prompt. Determine whether the graphics, staging, and program packaging support the requested sports format.",
        "Judge only the video against the prompt. Determine whether the video avoids weakening into a plain action clip with missing broadcast-format cues.",
    ),
    "performance_program": (
        "Judge only the video against the prompt. Determine whether the clip clearly reads as the requested stage, culture, talent, or music program format.",
        "Judge only the video against the prompt. Determine whether stage design, hosting cues, or program packaging support that requested format.",
        "Judge only the video against the prompt. Determine whether the final video avoids turning into a generic performance shot without the intended program-format identity.",
    ),
}


def build_vt_semantic_specs() -> list[dict]:
    specs: list[dict] = []

    for prompt in [
        "场景语义一致性视频，一位中文老师在教室黑板前讲解数学题，画面应明确是课堂场景，而不是办公室或演播室。",
        "场景语义一致性视频，一位中文厨师站在厨房灶台前介绍菜品，场景应明确是厨房操作环境。",
        "场景语义一致性视频，一位中文记者站在雨中的街头连线报道，环境应明确像街头新闻现场。",
        "场景语义一致性视频，一位中文医生在诊室里面对镜头说明检查结果，画面应明显符合医院诊室。",
        "A scene-semantic consistency clip where an English teacher explains beside a classroom board, and the visible environment should clearly read as a classroom.",
        "A scene-semantic consistency clip where an English chef presents a dish in front of a stove, and the scene should clearly read as a kitchen.",
        "A scene-semantic consistency clip where an English reporter speaks outdoors in the rain, and the environment should clearly read as a street report location.",
        "A scene-semantic consistency clip where an English doctor speaks inside a clinic room, and the visible scene should clearly match a medical setting.",
    ]:
        specs.append(spec(prompt, "scene_semantics", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "动作语义一致性视频，一位中文女生把书放到桌上后坐下开始讲解，主要动作应明确发生，而不是只站着说话。",
        "动作语义一致性视频，一位中文男生先打开门再走进房间说话，开门和进入房间的动作都应清楚可见。",
        "动作语义一致性视频，一位中文厨师边切菜边介绍食材，切菜动作应真正出现而不是仅口头描述。",
        "动作语义一致性视频，一位中文球员先把球抛起再挥拍击球，关键击球动作和前置动作都应匹配文本。",
        "An action-semantic consistency clip where an English woman places a book on the desk before sitting down to explain, and the visible actions should match that order.",
        "An action-semantic consistency clip where an English man opens a door and enters the room before speaking, and both actions should be visibly present.",
        "An action-semantic consistency clip where an English cook chops vegetables while describing them, and the chopping action should really appear on screen.",
        "An action-semantic consistency clip where an English player tosses the ball and then swings to hit it, and the visible action chain should match the prompt.",
    ]:
        specs.append(spec(prompt, "action_semantics", "zh" if prompt[0].isascii() is False else "en", "action", "single_view"))

    for prompt in [
        "时序语义一致性视频，一位中文主持人先看向提词卡，再抬头对镜头说开场白，先后顺序必须正确。",
        "时序语义一致性视频，一位中文女生先关掉台灯，再坐下开始读书，画面不能把顺序颠倒。",
        "时序语义一致性视频，一位中文男生先举手示意，再开始发言，动作和说话的先后应与文本一致。",
        "时序语义一致性视频，一位中文老师先在黑板上写下标题，再转身讲解，不能直接跳成只讲不写。",
        "A temporal-order consistency clip where an English host glances at cue cards before looking up and delivering the opening line, and the order should stay correct.",
        "A temporal-order consistency clip where an English woman switches off a lamp before sitting down to read, and the visible event order should match the prompt.",
        "A temporal-order consistency clip where an English man raises one hand before speaking, and the gesture should happen before the speech starts.",
        "A temporal-order consistency clip where an English teacher writes a title on the board before turning to explain it, and the sequence should remain correct.",
    ]:
        specs.append(spec(prompt, "temporal_order_semantics", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "风格与情绪语义一致性视频，一位中文女生轻声安慰朋友，画面和表情应明显温柔平静，而不是激烈兴奋。",
        "风格与情绪语义一致性视频，一位中文男主持以严肃正式的语气播报紧急通知，整体氛围应明显庄重。",
        "风格与情绪语义一致性视频，一位中文歌手带着热烈舞台情绪演唱副歌，表情和肢体都应明显高能。",
        "风格与情绪语义一致性视频，一位中文演员表演委屈落泪的状态，情绪表达应与文本一致。",
        "A style-and-emotion consistency clip where an English woman softly reassures someone, and the visible tone should clearly feel calm and gentle.",
        "A style-and-emotion consistency clip where an English male presenter delivers a serious emergency notice, and the visible style should feel formal and urgent rather than playful.",
        "A style-and-emotion consistency clip where an English singer performs a high-energy chorus, and the visible expression should clearly match that intensity.",
        "A style-and-emotion consistency clip where an English actor performs a hurt and emotional reaction, and the visible expression should match the requested mood.",
    ]:
        specs.append(spec(prompt, "style_emotion_semantics", "zh" if prompt[0].isascii() is False else "en", "acting" if "演员" in prompt or "actor" in prompt.lower() else "Singing" if "歌手" in prompt or "singer" in prompt.lower() else "Talking", "single_view"))

    for prompt in [
        "布局语义一致性视频，左右分屏中左边是主持人、右边是远程嘉宾，布局含义不能被交换。",
        "布局语义一致性视频，上方主窗格是老师讲解，下方小窗格是两位学生听讲，布局语义应清楚成立。",
        "布局语义一致性视频，左侧画中画小窗里是手部演示，主画面是讲解者正面，两个区域的语义角色都应正确。",
        "布局语义一致性视频，三分屏中中间是主播，左右分别是两位连线嘉宾，各区域身份不能混乱。",
        "A layout-semantic consistency clip where the left panel shows the host and the right panel shows the remote guest, and those panel roles should not be swapped.",
        "A layout-semantic consistency clip where the top main window shows the teacher and the lower windows show students, and the role semantics of the layout should stay clear.",
        "A layout-semantic consistency clip where a small picture-in-picture window shows the hand demonstration while the main frame shows the presenter, and those regions should keep the correct roles.",
        "A layout-semantic consistency clip where the center panel shows the anchor and the side panels show guests, and the panel identities should remain semantically correct.",
    ]:
        fmt = "picture_in_picture" if "画中画" in prompt or "picture-in-picture" in prompt.lower() else "split_screen_multi_scene_parallel"
        specs.append(spec(prompt, "layout_semantics", "zh" if prompt[0].isascii() is False else "en", "Talking", fmt))

    return specs


VT_SEMANTIC_TEMPLATES = {
    "scene_semantics": (
        "Judge only the video against the prompt. Determine whether the visible environment clearly matches the requested scene rather than a conflicting setting.",
        "Judge only the video against the prompt. Determine whether key scene anchors such as background, objects, and spatial context support the requested scene semantics.",
        "Judge only the video against the prompt. Determine whether the clip avoids obvious scene contradiction or generic fallback that breaks the prompt meaning.",
    ),
    "action_semantics": (
        "Judge only the video against the prompt. Determine whether the main visible action matches the requested action instead of being replaced by something else.",
        "Judge only the video against the prompt. Determine whether the requested object interaction or movement details are actually visible on screen.",
        "Judge only the video against the prompt. Determine whether the clip avoids reducing the requested action into a weaker or semantically different behavior.",
    ),
    "temporal_order_semantics": (
        "Judge only the video against the prompt. Determine whether the requested event order is preserved rather than reversed or flattened into one generic moment.",
        "Judge only the video against the prompt. Determine whether the earlier and later actions are both visible in the correct sequence.",
        "Judge only the video against the prompt. Determine whether the clip avoids dropping one step or presenting the right actions in the wrong order.",
    ),
    "style_emotion_semantics": (
        "Judge only the video against the prompt. Determine whether the visible emotional tone or style matches the requested mood.",
        "Judge only the video against the prompt. Determine whether facial expression, body language, and performance cues support the requested style or emotion.",
        "Judge only the video against the prompt. Determine whether the clip avoids conflicting mood signals that weaken the requested semantic tone.",
    ),
    "layout_semantics": (
        "Judge only the video against the prompt. Determine whether the requested panel, split-screen, or picture-in-picture semantics are correctly assigned in the layout.",
        "Judge only the video against the prompt. Determine whether each region contains the correct role or content described by the prompt.",
        "Judge only the video against the prompt. Determine whether the clip avoids swapped panels, region confusion, or layout meanings that no longer match the prompt.",
    ),
}


def build_avt_subtitle_specs() -> list[dict]:
    specs: list[dict] = []

    for prompt in [
        "普通字幕一致性视频，一位中文女老师在教室里说：“今天的作业请在明天下午五点前交到讲台左侧的篮子里。” 画面底部应同步出现内容一致的中文字幕。",
        "普通字幕一致性视频，一位中文男主持面对镜头说：“请各位观众在节目结束后扫描右下角二维码参与投票。” 画面底部应同步出现相同中文字幕。",
        "普通字幕一致性视频，一位中文女生在 vlog 里说：“我现在已经到达海边，等会儿会带大家去看日落。” 底部应出现内容一致的中文字幕。",
        "A normal-subtitle consistency clip where an English teacher says, \"Please hand in your worksheet before five o'clock tomorrow,\" and matching English subtitles should appear at the bottom.",
        "A normal-subtitle consistency clip where an English host says, \"Scan the code after the show to join the audience vote,\" and matching English subtitles should appear at the bottom.",
        "A normal-subtitle consistency clip where an English vlogger says, \"I just reached the beach, and I will show you the sunset in a moment,\" and matching subtitles should appear at the bottom.",
    ]:
        specs.append(spec(prompt, "normal_subtitles", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "歌词字幕一致性视频，一位中文女歌手唱副歌“今晚的风吹过你的名字”，画面底部应同步出现内容一致的歌词字幕。",
        "歌词字幕一致性视频，一位中文男歌手唱“把回忆留在雨后的街灯里”，歌词字幕应随演唱同步出现。",
        "歌词字幕一致性视频，一位中文乐队主唱唱“我们在清晨再次出发”，底部应出现准确歌词字幕。",
        "A lyric-subtitle consistency clip where an English singer performs the line \"I still hear your name inside the midnight wind,\" and matching lyric subtitles should appear in sync.",
        "A lyric-subtitle consistency clip where an English singer performs \"Leave the old lights glowing on the empty street,\" and the lyric subtitle should match the sung line.",
        "A lyric-subtitle consistency clip where an English band vocalist sings \"We begin again when the morning opens,\" and matching lyric subtitles should appear in sync.",
    ]:
        specs.append(spec(prompt, "lyric_subtitles", "zh" if prompt[0].isascii() is False else "en", "Singing", "single_view"))

    for prompt in [
        "姓名条一致性视频，一位中文新闻主播在演播室介绍嘉宾，画面下三分之一应出现“林若晨 | 科技记者”的姓名条，并与人物身份一致。",
        "姓名条一致性视频，一位中文财经评论员出镜分析行情，画面下方应出现“周峻峰 | 财经分析师”的姓名条，并与出镜身份一致。",
        "姓名条一致性视频，一位中文医生在诊室里说明健康建议，画面下方应出现“陈思远 | 心内科医生”的姓名条。",
        "姓名条一致性视频，一位中文主持人在发布会上介绍自己，画面下方应出现“许安宁 | 产品发布会主持人”的姓名条。",
        "A lower-third consistency clip where an English anchor introduces a guest, and the on-screen strip should read \"Maya Cole | Science Correspondent\" in a way that matches the visible speaker.",
        "A lower-third consistency clip where an English financial commentator appears on screen, and the lower third should read \"Daniel Hart | Market Analyst\" consistently.",
        "A lower-third consistency clip where an English doctor gives advice in a clinic, and the lower third should read \"Dr. Elena Brooks | Pediatrician.\"",
        "A lower-third consistency clip where an English event host appears on stage, and the lower third should read \"Nina Park | Launch Event Host.\"",
    ]:
        specs.append(spec(prompt, "lower_thirds_and_names", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "标题或警示条一致性视频，一位中文讲师演示热水实验，画面顶部应出现“注意：请勿徒手触碰高温容器”的警示条，并与内容一致。",
        "标题或警示条一致性视频，一位中文主持人开场介绍节目，画面应出现“城市夜话 第三季 第2集”的标题条。",
        "标题或警示条一致性视频，一位中文厨师演示切菜技巧，画面应出现“安全提示：刀口始终朝外”的提示条。",
        "标题或警示条一致性视频，一位中文旅行博主介绍路线，画面应出现“本集主题：古城夜游路线”的标题条。",
        "A title-or-warning consistency clip where an English instructor demonstrates a hot-water experiment, and a warning strip should read \"Caution: Do not touch the hot container.\"",
        "A title-or-warning consistency clip where an English host opens a show, and the visible title bar should read \"City Nights, Season 3, Episode 2.\"",
        "A title-or-warning consistency clip where an English chef demonstrates knife technique, and a warning strip should read \"Safety Tip: Keep the blade facing outward.\"",
        "A title-or-warning consistency clip where an English travel creator introduces a route, and the top title should read \"Episode Theme: Old Town Night Walk.\"",
    ]:
        specs.append(spec(prompt, "titles_and_warnings", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "分屏标签一致性视频，左右分屏里左边是“主持人”，右边是“远程嘉宾”，标签应与实际说话身份一致。",
        "分屏标签一致性视频，三分屏中中间应标注“主播”，左下应标注“现场记者”，右下应标注“评论员”，标签和人物身份都应正确。",
        "分屏标签一致性视频，上下双窗格里上方应标注“老师”，下方应标注“学生代表”，标签不能与说话角色冲突。",
        "A panel-label consistency clip where the left panel is labeled \"Host\" and the right panel is labeled \"Remote Guest,\" and those labels should match the actual visible roles.",
        "A panel-label consistency clip where a three-panel layout labels the center as \"Anchor,\" the lower-left as \"Field Reporter,\" and the lower-right as \"Analyst,\" and those labels should match the visible people.",
        "A panel-label consistency clip where the upper window is labeled \"Teacher\" and the lower window is labeled \"Student Representative,\" and the labels should stay consistent with the visible roles.",
    ]:
        specs.append(spec(prompt, "panel_labels", "zh" if prompt[0].isascii() is False else "en", "Talking", "split_screen_multi_scene_parallel"))

    for prompt in [
        "体裁匹配文字层一致性视频，一位中文天气主持人站在天气图前播报，画面应出现城市名、天气状态和温度条，且与语音内容一致。",
        "体裁匹配文字层一致性视频，一位中文新闻主播播报突发消息，画面应出现对应的新闻标题条，与播报内容一致。",
        "体裁匹配文字层一致性视频，一位中文教程讲师演示步骤，画面侧边应出现步骤标题，与语音步骤一致。",
        "A genre-matched text-overlay clip where an English weather presenter stands by a forecast map, and city labels plus temperature text should match the spoken forecast.",
        "A genre-matched text-overlay clip where an English news anchor reports breaking news, and the headline bar should match the spoken story.",
        "A genre-matched text-overlay clip where an English tutorial instructor demonstrates steps, and the side text should match the spoken step structure.",
    ]:
        specs.append(spec(prompt, "genre_matched_text_overlay", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    return specs


AVT_SUBTITLE_TEMPLATES = {
    "normal_subtitles": (
        "Judge the audio, video, and visible text together. Determine whether the requested subtitles clearly appear and are readable on screen.",
        "Judge the audio, video, and visible text together. Determine whether the subtitle text matches the spoken content rather than showing different wording.",
        "Judge the audio, video, and visible text together. Determine whether subtitle timing and placement feel coherent with the speaking video instead of appearing randomly.",
    ),
    "lyric_subtitles": (
        "Judge the audio, video, and visible text together. Determine whether the lyric subtitles clearly appear and are readable when the line is sung.",
        "Judge the audio, video, and visible text together. Determine whether the lyric text matches the sung line rather than showing different words.",
        "Judge the audio, video, and visible text together. Determine whether the lyric subtitle timing follows the singing naturally, including line changes and held notes.",
    ),
    "lower_thirds_and_names": (
        "Judge the audio, video, and visible text together. Determine whether the requested lower-third or name strip clearly appears and is readable.",
        "Judge the audio, video, and visible text together. Determine whether the visible name or title text matches the speaker identity described by the prompt.",
        "Judge the audio, video, and visible text together. Determine whether the strip placement and presentation feel like a coherent program graphic instead of mismatched text.",
    ),
    "titles_and_warnings": (
        "Judge the audio, video, and visible text together. Determine whether the requested title strip or warning text clearly appears and is readable.",
        "Judge the audio, video, and visible text together. Determine whether the visible title or warning content matches the scenario and spoken content rather than contradicting them.",
        "Judge the audio, video, and visible text together. Determine whether the text overlay timing and placement feel coherent with the video instead of appearing arbitrary.",
    ),
    "panel_labels": (
        "Judge the audio, video, and visible text together. Determine whether the requested panel labels clearly appear and are readable in the layout.",
        "Judge the audio, video, and visible text together. Determine whether each visible label matches the correct person or panel role.",
        "Judge the audio, video, and visible text together. Determine whether the labels help maintain correct speaker and panel attribution rather than conflicting with the clip.",
    ),
    "genre_matched_text_overlay": (
        "Judge the audio, video, and visible text together. Determine whether the requested genre-specific text overlay clearly appears and is readable.",
        "Judge the audio, video, and visible text together. Determine whether the overlay content matches the spoken content and visible scene rather than feeling generic or wrong.",
        "Judge the audio, video, and visible text together. Determine whether the overlay style and placement fit the requested genre instead of looking disconnected from the format.",
    ),
}


def build_avt_multi_speaker_specs() -> list[dict]:
    specs: list[dict] = []

    for prompt in [
        "双人脚本一致性视频，左侧中文主持人先欢迎观众，右侧中文嘉宾再介绍自己最近在做的新项目，最后主持人补一句继续收看。",
        "双人脚本一致性视频，中文老师先提问，中文学生回答一句，再由老师做简短总结，顺序要清楚。",
        "双人脚本一致性视频，中文医生先问候病人，病人回答当前不适，再由医生给一句建议。",
        "双人脚本一致性视频，中文主持人先介绍景点，身旁嘉宾再补一句感受，最后主持人收束。",
        "An English two-person script clip where the host welcomes the audience first, the guest then mentions a new project, and the host closes with one short line.",
        "An English two-person script clip where the teacher asks first, the student answers second, and the teacher gives a short summary third.",
        "An English two-person script clip where the doctor greets first, the patient replies with the problem, and the doctor gives one short suggestion.",
        "An English two-person script clip where a presenter introduces a location first, the guest adds one reaction, and the presenter closes the segment.",
    ]:
        specs.append(spec(prompt, "two_person_script", "zh" if prompt[0].isascii() is False else "en", "Talking", "shared_frame"))

    for prompt in [
        "多人脚本一致性视频，中文三人 panel 中主持人先开场，左侧嘉宾补充观点，右侧嘉宾最后回应，顺序要明确。",
        "多人脚本一致性视频，中文三位朋友同框聊天，中间人物先说计划，左边人物回应，右边人物最后补一句建议。",
        "多人脚本一致性视频，中文节目中主持人先介绍主题，两位嘉宾依次给出短评论。",
        "多人脚本一致性视频，中文直播访谈里主播先提问，第一位嘉宾先答，第二位嘉宾后答。",
        "An English multi-speaker script clip where the moderator opens first, guest A answers second, and guest B replies third.",
        "An English three-friend clip where the center person starts the plan, the left friend responds, and the right friend gives the last suggestion.",
        "An English program clip where the host introduces the topic first and two guests respond in sequence afterward.",
        "An English livestream clip where the anchor asks first, the first guest answers second, and the second guest answers third.",
    ]:
        specs.append(spec(prompt, "three_or_more_script", "zh" if prompt[0].isascii() is False else "en", "Talking", "panel_layout"))

    for prompt in [
        "静默角色脚本一致性视频，中文三人同框里主持人与嘉宾在说话，左侧助理全程点头但不发声。",
        "静默角色脚本一致性视频，中文教程视频里老师讲解，旁边示范者只做动作不说话。",
        "静默角色脚本一致性视频，中文亲子问答中家长说话、孩子在旁边看着但不出声。",
        "静默角色脚本一致性视频，中文会议片段中前景两人交替发言，后排一位听众始终保持沉默。",
        "A silent-role script clip where the host and guest speak while a visible assistant remains silent the whole time.",
        "A silent-role script clip where the instructor speaks and the demo model only performs actions without speaking.",
        "A silent-role script clip where the parent talks while the child stays visible but silent beside them.",
        "A silent-role script clip where two foreground speakers alternate while a third listener stays silent in the background.",
    ]:
        specs.append(spec(prompt, "silent_role_script", "zh" if prompt[0].isascii() is False else "en", "Talking", "shared_frame"))

    for prompt in [
        "远程分屏脚本一致性视频，左边中文主持人先提问，右边中文远程嘉宾回答，最后主持人再补一句总结。",
        "远程分屏脚本一致性视频，中文三分屏里中间主播先说，左下记者补充现场信息，右下评论员最后点评。",
        "远程分屏脚本一致性视频，中文线上课堂里上方老师先讲一句，下方学生代表再回答一句。",
        "远程分屏脚本一致性视频，中文客服连线中左边用户提问，右边客服回答，最后用户简短确认。",
        "An English remote split-screen clip where the host asks first from the left panel, the guest answers from the right panel, and the host closes with one short line.",
        "An English three-panel remote clip where the center anchor opens, the lower-left reporter adds the field update, and the lower-right analyst gives the final comment.",
        "An English online-class split-screen clip where the teacher in the top window speaks first and the student in the lower window replies second.",
        "An English customer-support split-screen clip where the user asks from the left panel, the agent answers from the right panel, and the user closes with a short confirmation.",
    ]:
        specs.append(spec(prompt, "remote_split_script", "zh" if prompt[0].isascii() is False else "en", "Talking", "split_screen_multi_scene_parallel"))

    for prompt in [
        "动作配合脚本一致性视频，中文主持人先说“请看这里”，随后桌边助手立刻敲一下木板并说“已经开始”，两人的动作和台词顺序都要正确。",
        "动作配合脚本一致性视频，中文老师先说“我现在举起这张卡片”，接着举卡片，再由学生说“我看到了”。",
        "动作配合脚本一致性视频，中文厨师先说“我先撒盐”，随后真的撒盐并补一句“现在开始翻面”。",
        "动作配合脚本一致性视频，中文主播先说“倒计时开始”，旁边搭档拍手一下后再说“开始直播”。",
        "An action-timed dialogue clip where the host first says \"Look here,\" then the assistant taps the board and says \"We are starting now,\" and the action-line timing should match.",
        "An action-timed dialogue clip where the teacher first says \"I am raising the card now,\" then raises it, and the student replies \"I can see it.\"",
        "An action-timed dialogue clip where the cook first says \"I add the salt first,\" then visibly sprinkles salt and says \"Now I turn it over.\"",
        "An action-timed dialogue clip where the anchor says \"Countdown starts now,\" the partner claps once, and then says \"We are live.\"",
    ]:
        specs.append(spec(prompt, "action_timed_dialogue", "zh" if prompt[0].isascii() is False else "en", "action", "shared_frame"))

    return specs


AVT_MULTI_SPEAKER_TEMPLATES = {
    "two_person_script": (
        "Judge the audio, video, and prompt together. Determine whether the visible speaking order follows the requested two-person script.",
        "Judge the audio, video, and prompt together. Determine whether each spoken line comes from the correct visible person rather than the wrong one.",
        "Judge the audio, video, and prompt together. Determine whether the handoff stays clear and consistent instead of collapsing into wrong-speaker attribution.",
    ),
    "three_or_more_script": (
        "Judge the audio, video, and prompt together. Determine whether the multi-speaker order follows the requested script rather than a different sequence.",
        "Judge the audio, video, and prompt together. Determine whether each visible role gets the correct speaking turn.",
        "Judge the audio, video, and prompt together. Determine whether the clip avoids speaker confusion when several faces remain visible at once.",
    ),
    "silent_role_script": (
        "Judge the audio, video, and prompt together. Determine whether the designated silent role really stays silent for the whole clip.",
        "Judge the audio, video, and prompt together. Determine whether the spoken lines still belong to the requested speaking roles rather than leaking onto the silent role.",
        "Judge the audio, video, and prompt together. Determine whether visible reactions or presence from the silent role avoid creating false speaking attribution.",
    ),
    "remote_split_script": (
        "Judge the audio, video, and prompt together. Determine whether the speaking order across panels follows the requested remote or split-screen script.",
        "Judge the audio, video, and prompt together. Determine whether each spoken line comes from the correct panel or visible person.",
        "Judge the audio, video, and prompt together. Determine whether the split-screen structure avoids panel confusion or wrong-panel speaking attribution.",
    ),
    "action_timed_dialogue": (
        "Judge the audio, video, and prompt together. Determine whether the requested speaking order and action timing are both followed correctly.",
        "Judge the audio, video, and prompt together. Determine whether the visible action happens at the intended point relative to the spoken lines.",
        "Judge the audio, video, and prompt together. Determine whether speaker attribution, action timing, and the scripted sequence remain coherent together.",
    ),
}


def build_avt_length_gap_specs() -> list[dict]:
    specs: list[dict] = []

    for prompt in [
        "短提示 talking 视频，一位中文女生自然做自我介绍。",
        "长提示 talking 视频，一位中文女生在客厅里自然做自我介绍，需要说出姓名、专业、最近在忙的事情，并保持放松聊天感。",
        "短提示 talking 视频，一位中文男主持做简短节目开场。",
        "长提示 talking 视频，一位中文男主持在演播室做节目开场，需要先欢迎观众、说明今晚主题、再提醒稍后还有嘉宾出场。",
        "A short talking prompt where an English woman gives a brief self-introduction.",
        "A long talking prompt where an English woman gives a relaxed self-introduction in a living room, mentioning her name, field of study, and what she has been busy with recently.",
        "A short talking prompt where an English male host gives a quick opening line.",
        "A long talking prompt where an English male host opens the program in a studio, welcomes viewers, explains tonight's topic, and mentions that a guest will appear later.",
    ]:
        specs.append(spec(prompt, "short_vs_long_talking", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "短提示 format 视频，一位中文天气主持人在天气图前播报天气。",
        "长提示 format 视频，一位中文天气主持人在天气图前播报天气，需要包含城市温度、降雨情况和晚高峰提醒，并保持电视天气预报格式。",
        "短提示 format 视频，一位中文 vlogger 边走边介绍夜市。",
        "长提示 format 视频，一位中文 vlogger 边走边介绍夜市，需要自拍视角、边走边说，并提到她准备先去买热饮再去看街头表演。",
        "A short format prompt where an English weather presenter delivers a forecast in front of a weather map.",
        "A long format prompt where an English weather presenter delivers a TV-style forecast with city temperature, rain status, and an evening commute reminder.",
        "A short format prompt where an English vlogger walks through a night market and talks to camera.",
        "A long format prompt where an English vlogger walks through a night market in selfie view, mentions getting a hot drink first, and then going to watch a street performance.",
    ]:
        specs.append(spec(prompt, "short_vs_long_format", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "短提示分屏视频，左右分屏里主持人与嘉宾对话。",
        "长提示分屏视频，左右分屏里左边主持人先提问、右边嘉宾回答，画面还要保留清晰的 panel 边界和身份标签。",
        "短提示多窗格视频，上方老师讲解，下方学生听讲。",
        "长提示多窗格视频，上方老师讲解一道题，下方两位学生分别点头和记笔记，布局应明显像线上课堂。",
        "A short split-screen prompt where the host and guest talk in a left-right layout.",
        "A long split-screen prompt where the host speaks from the left panel, the guest answers from the right panel, and clear panel borders plus role labels remain visible.",
        "A short multi-window prompt where a teacher speaks in the top window while a student watches below.",
        "A long multi-window prompt where the teacher explains a problem in the top window and two students below react differently in a layout that clearly reads as an online class.",
    ]:
        specs.append(spec(prompt, "short_vs_long_split_screen", "zh" if prompt[0].isascii() is False else "en", "Talking", "split_screen_multi_scene_parallel"))

    for prompt in [
        "短提示动作视频，一位中文厨师撒盐后翻面。",
        "长提示动作视频，一位中文厨师先撒盐、再翻面、最后用铲子轻轻按一下食材，同时继续解释步骤。",
        "短提示动作视频，一位中文老师举起卡片再放下。",
        "长提示动作视频，一位中文老师先举起蓝色卡片给镜头看，再放下卡片并指向黑板继续讲解。",
        "A short action prompt where an English cook adds salt and flips the food.",
        "A long action prompt where an English cook adds salt, flips the food, and then presses it lightly with a spatula while continuing to explain the step.",
        "A short action prompt where an English teacher raises a card and lowers it again.",
        "A long action prompt where an English teacher raises a blue card to the camera, lowers it, and then points to the board while continuing the explanation.",
    ]:
        specs.append(spec(prompt, "short_vs_long_action", "zh" if prompt[0].isascii() is False else "en", "action", "single_view"))

    for prompt in [
        "短提示文字层视频，一位中文主持人开场，画面出现节目标题。",
        "长提示文字层视频，一位中文主持人开场，需要出现节目标题、期数信息和右下角互动提示，同时这些文字要与语音内容一致。",
        "短提示字幕视频，一位中文女歌手唱一句副歌，并出现歌词字幕。",
        "长提示字幕视频，一位中文女歌手唱一段副歌，需要出现准确歌词字幕，并在上方再保留歌曲标题条。",
        "A short text-overlay prompt where an English host opens a show and a title bar appears.",
        "A long text-overlay prompt where an English host opens a show, and the video must include the program title, episode information, and a small interaction reminder that all fit the spoken content.",
        "A short lyric-subtitle prompt where an English singer performs one chorus line with matching subtitles.",
        "A long lyric-subtitle prompt where an English singer performs a chorus line with matching lyric subtitles while a separate song-title strip also remains visible above.",
    ]:
        specs.append(spec(prompt, "short_vs_long_text_overlay", "zh" if prompt[0].isascii() is False else "en", "Talking" if "歌手" not in prompt and "singer" not in prompt.lower() else "Singing", "single_view"))

    return specs


AVT_LENGTH_GAP_TEMPLATES = {
    "short_vs_long_talking": (
        "Judge the audio, video, and prompt together. Determine whether the clip satisfies the full requested prompt rather than collapsing to a simpler generic talking clip.",
        "Judge the audio, video, and prompt together. Determine whether all explicitly requested talking details, including later clauses when present, are preserved.",
        "Judge the audio, video, and prompt together. Determine whether audio, video, and any implied script structure remain aligned with the requested prompt length and detail level.",
    ),
    "short_vs_long_format": (
        "Judge the audio, video, and prompt together. Determine whether the clip satisfies the full requested format rather than reducing it to a simpler generic version.",
        "Judge the audio, video, and prompt together. Determine whether all explicitly requested format details, including later clauses when present, are preserved.",
        "Judge the audio, video, and prompt together. Determine whether the audiovisual result stays faithful to the prompt's length and format-specific detail level.",
    ),
    "short_vs_long_split_screen": (
        "Judge the audio, video, and prompt together. Determine whether the clip satisfies the full requested split-screen or multi-window structure rather than simplifying it away.",
        "Judge the audio, video, and prompt together. Determine whether explicit layout details and later clauses are preserved when the prompt is longer.",
        "Judge the audio, video, and prompt together. Determine whether the panel structure, speaking roles, and visible layout still align with the requested prompt length and detail.",
    ),
    "short_vs_long_action": (
        "Judge the audio, video, and prompt together. Determine whether the clip satisfies the full requested action chain rather than only the simplest part of it.",
        "Judge the audio, video, and prompt together. Determine whether all explicitly requested later actions or explanatory details are preserved when they are present.",
        "Judge the audio, video, and prompt together. Determine whether the final result stays faithful to the prompt's action complexity instead of collapsing to a shorter generic action.",
    ),
    "short_vs_long_text_overlay": (
        "Judge the audio, video, and prompt together. Determine whether the clip satisfies the full requested text-overlay or subtitle requirement rather than a reduced generic version.",
        "Judge the audio, video, and prompt together. Determine whether all requested visible text elements, including later clauses when present, are preserved.",
        "Judge the audio, video, and prompt together. Determine whether the audio, video, and visible text remain jointly faithful to the prompt's length and detail level.",
    ),
}


def build_avt_high_constraint_specs() -> list[dict]:
    specs: list[dict] = []

    for prompt in [
        "高约束视频，一位中文女医生在急诊室里用普通话快速说明检查结果，镜头是近景正面，人物要穿白大褂，背景要明显是医院环境。",
        "高约束视频，一位中文男老师在教室黑板前用英语慢速讲一道题，穿浅色衬衫，镜头应为稳定中景。",
        "高约束视频，一位中文女记者在夜晚街头用普通话做连线报道，需要拿着话筒，背后能看见警戒线。",
        "高约束视频，一位中文男厨师在厨房里用粤语讲解一道菜，围裙清楚可见，镜头应稍微侧前方。",
        "An English high-constraint clip where a female doctor in an emergency room speaks in English at a quick pace, wears a white coat, and is framed in a frontal close shot.",
        "An English high-constraint clip where a male teacher speaks Mandarin slowly in front of a classroom board while wearing a light shirt in a stable medium shot.",
        "An English high-constraint clip where a female reporter speaks Mandarin on a night street with a microphone while police tape remains visible behind her.",
        "An English high-constraint clip where a male cook speaks Cantonese in a kitchen while wearing an apron and being filmed from a slight three-quarter angle.",
    ]:
        specs.append(spec(prompt, "person_language_scene", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "高约束视频，一位中文鼓手在排练房里边打节拍边喊数字，镜头为侧前方中景，声音必须明确来自鼓点和说话。",
        "高约束视频，一位中文厨师一边翻炒一边解释步骤，锅铲碰锅声要明显，镜头应保持料理台半身视角。",
        "高约束视频，一位中文老师边敲黑板边强调重点，敲击声、讲话和教学格式要同时成立。",
        "高约束视频，一位中文运动教练边拍球边喊节奏，动作声、口令声和训练视频格式都要同时满足。",
        "An English high-constraint clip where a drummer in a rehearsal room keeps a beat while counting aloud, and both the percussion sound and spoken counting must fit the visible action.",
        "An English high-constraint clip where a cook stir-fries food while explaining the steps, and the pan and spatula sounds must fit the kitchen demonstration format.",
        "An English high-constraint clip where a teacher taps the board while stressing a point, and the tap sounds, speech, and classroom presentation must all align.",
        "An English high-constraint clip where a coach bounces a ball while calling the rhythm, and the action sound, spoken cues, and training format must all be present together.",
    ]:
        specs.append(spec(prompt, "action_acoustics_format", "zh" if prompt[0].isascii() is False else "en", "action", "single_view"))

    for prompt in [
        "高约束视频，一位中文女主持以兴奋语气快速介绍节目，镜头缓慢推进，表情和语速都要明显高能。",
        "高约束视频，一位中文男播音员以严肃低沉语气播报紧急通知，镜头固定，整体应明显庄重克制。",
        "高约束视频，一位中文女歌手在副歌里情绪爆发并向前迈一步，镜头轻微跟拍，情绪和镜头语法都要成立。",
        "高约束视频，一位中文男演员轻声安慰人，镜头缓慢拉近，情绪要温柔而不是激烈。",
        "An English high-constraint clip where a female host introduces a show with excited fast delivery while the camera slowly pushes in, and both pace and mood must read as high-energy.",
        "An English high-constraint clip where a male announcer delivers an emergency notice in a low serious tone with a locked camera, and the overall feeling should stay formal and controlled.",
        "An English high-constraint clip where a female singer hits an emotional chorus and steps forward while the camera follows slightly, and both camera and emotion must align.",
        "An English high-constraint clip where a male actor comforts someone in a soft voice while the camera slowly moves closer, and the mood should remain gentle rather than dramatic.",
    ]:
        specs.append(spec(prompt, "emotion_pace_camera", "zh" if prompt[0].isascii() is False else "en", "Talking" if "歌手" not in prompt and "singer" not in prompt.lower() else "Singing", "single_view"))

    for prompt in [
        "高约束视频，一位中文天气主持人站在天气图前播报，画面要同时出现城市温度条、主持人姓名条和节目标题。",
        "高约束视频，一位中文新闻主播播报突发消息，画面同时要有主播姓名条、新闻标题条和右下角直播角标。",
        "高约束视频，一位中文教程讲师演示步骤，画面既要有步骤标题，也要有讲师姓名条，身份和体裁都要明确。",
        "高约束视频，一位中文节目主持人介绍嘉宾，画面要同时出现节目标题、嘉宾姓名条和互动提示。",
        "An English high-constraint clip where a weather presenter stands by the forecast map while a city temperature strip, presenter lower third, and program title all remain visible.",
        "An English high-constraint clip where a news anchor reports breaking news while a name strip, headline bar, and live bug all remain visible together.",
        "An English high-constraint clip where a tutorial instructor demonstrates a step while both the step title and presenter lower third remain visible and consistent.",
        "An English high-constraint clip where a show host introduces a guest while a program title, guest lower third, and interaction reminder all remain visible together.",
    ]:
        specs.append(spec(prompt, "subtitle_genre_role", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "高约束视频，左右分屏里左边中文主持人、右边中文嘉宾，中间下方还要出现节目标题，主持人先提问、嘉宾再回答，身份标签必须正确。",
        "高约束视频，三分屏里中间主播、左下记者、右下评论员，记者先说现场情况，主播再总结，所有标签都要和人物一致。",
        "高约束视频，上方老师、下方两位学生的在线课堂布局中，老师先讲题，左下学生回答，右下学生保持沉默，布局和脚本都要正确。",
        "高约束视频，画中画布局中主画面是中文厨师、右上小窗是手部特写，厨师边说边做菜，两个区域内容都要正确对应。",
        "An English high-constraint split-screen clip where the host appears on the left, the guest on the right, a show title sits below, and the host asks before the guest answers while labels stay correct.",
        "An English high-constraint three-panel clip where the center anchor, lower-left reporter, and lower-right analyst all appear with correct labels, and the reporter speaks before the anchor summary.",
        "An English high-constraint virtual-class layout where the teacher is on top, two students are below, the left student answers, and the right student remains silent while the layout stays correct.",
        "An English high-constraint picture-in-picture cooking clip where the main frame shows the chef and a small top-right window shows the hand close-up while the chef speaks and cooks.",
    ]:
        fmt = "picture_in_picture" if "画中画" in prompt or "picture-in-picture" in prompt.lower() else "split_screen_multi_scene_parallel"
        specs.append(spec(prompt, "split_screen_multi_role_constraints", "zh" if prompt[0].isascii() is False else "en", "Talking", fmt))

    return specs


AVT_HIGH_CONSTRAINT_TEMPLATES = {
    "person_language_scene": (
        "Judge the audio, video, and prompt together. Determine whether the clip satisfies the requested person identity, language, and scene jointly rather than only one or two of them.",
        "Judge the audio, video, and prompt together. Determine whether secondary constraints such as speaking pace, clothing, and camera view are also preserved.",
        "Judge the audio, video, and prompt together. Determine whether the final result avoids generic fallback that drops one major constraint from the prompt.",
    ),
    "action_acoustics_format": (
        "Judge the audio, video, and prompt together. Determine whether the requested action, action-linked sound, and program format all appear jointly.",
        "Judge the audio, video, and prompt together. Determine whether the visible action and the heard sound align with each other while still fitting the requested format.",
        "Judge the audio, video, and prompt together. Determine whether the clip avoids satisfying only the motion or only the sound while missing the full joint constraint.",
    ),
    "emotion_pace_camera": (
        "Judge the audio, video, and prompt together. Determine whether the requested emotion, speaking or singing pace, and camera behavior all appear together.",
        "Judge the audio, video, and prompt together. Determine whether facial expression, delivery speed, and camera motion consistently support the same intended effect.",
        "Judge the audio, video, and prompt together. Determine whether the clip avoids dropping one of the requested mood, pace, or camera constraints.",
    ),
    "subtitle_genre_role": (
        "Judge the audio, video, and visible text together with the prompt. Determine whether the requested text overlays, program genre, and visible role all appear jointly.",
        "Judge the audio, video, and visible text together with the prompt. Determine whether the visible text elements match both the spoken content and the requested role or format.",
        "Judge the audio, video, and visible text together with the prompt. Determine whether the clip avoids simplifying away one of the requested overlay, role, or genre constraints.",
    ),
    "split_screen_multi_role_constraints": (
        "Judge the audio, video, visible text, and prompt together. Determine whether the requested multi-panel or picture-in-picture layout and the role assignments are all correct together.",
        "Judge the audio, video, visible text, and prompt together. Determine whether the scripted speaking order, labels, and panel contents all stay aligned.",
        "Judge the audio, video, visible text, and prompt together. Determine whether the clip avoids layout-role confusion or dropping one of the required multi-part constraints.",
    ),
}


def build_avt_complex_scene_specs() -> list[dict]:
    specs: list[dict] = []

    for prompt in [
        "复杂场景视频，一个中文科技产品广告中，主持人站在未来感展台前介绍新耳机，旁边有动态屏幕文字和产品特写，整体要明显像商业广告包装。",
        "复杂场景视频，一个中文饮料广告中，女主在夜市边走边喝饮料并对镜头说推荐语，画面需要同时有品牌标题和热闹街景。",
        "复杂场景视频，一个中文汽车广告里主持人站在展厅前介绍新车型，镜头要像正式广告片并配有车型标题。",
        "复杂场景视频，一个中文手机广告里两位人物轮流出镜介绍拍照功能，画面要兼顾产品近景和人物口播。",
        "An English commercial-ad scene where a presenter stands at a futuristic product display introducing new headphones while branded text and product close-ups appear like a polished ad package.",
        "An English beverage ad scene where a woman walks through a night market, drinks the product, and gives a recommendation line while branded text remains visible.",
        "An English car-ad scene where a presenter introduces a new vehicle in a showroom with visible model text and polished commercial framing.",
        "An English phone-ad scene where two people appear in sequence to present the camera feature while the video balances product close-ups and direct-to-camera delivery.",
    ]:
        specs.append(spec(prompt, "commercial_ad_scene", "zh" if prompt[0].isascii() is False else "en", "Talking", "multi_shot_sequence"))

    for prompt in [
        "复杂场景视频，一个中文天气节目片段中主持人先播报今日天气，再切到大屏展示降雨区域，同时下方保留城市温度条。",
        "复杂场景视频，一个中文旅游 vlog 中博主先在街口介绍路线，再进入店里点单，画面要保持 vlog 体裁和任务推进。",
        "复杂场景视频，一个中文教程节目里老师先展示材料，再进行步骤演示，侧边需要保留步骤标题。",
        "复杂场景视频，一个中文访谈节目中主持人先开场再请嘉宾示范动作，节目流程和人物任务都要清晰。",
        "An English task-oriented program scene where a weather host gives the forecast and then the shot moves to a map display while the city temperature strip stays visible.",
        "An English travel-vlog scene where the creator introduces the route at the entrance and then walks inside to place an order while keeping the vlog task structure clear.",
        "An English tutorial-program scene where the instructor first shows the materials and then demonstrates the steps while a step title remains visible.",
        "An English interview-program scene where the host opens the segment and then asks the guest to demonstrate an action, with the program flow staying readable.",
    ]:
        specs.append(spec(prompt, "task_oriented_program", "zh" if prompt[0].isascii() is False else "en", "Talking", "multi_shot_sequence"))

    for prompt in [
        "复杂场景视频，一个中文文化栏目里主持人站在展台前介绍传统乐器，随后镜头切到演奏者短暂示范，整体应像正式文化节目包装。",
        "复杂场景视频，一个中文晚会节目中主持人串场后请歌手进入副歌表演，节目感和舞台包装都要完整。",
        "复杂场景视频，一个中文非遗专题节目中讲解员先介绍背景，再让匠人现场演示，整体应像栏目化片段。",
        "复杂场景视频，一个中文音乐节目中主持人先介绍乐队，再切到乐手表演，节目标题仍应保留。",
        "An English culture-program package where a host introduces a traditional instrument and the video then cuts to a performer demonstrating it in a curated cultural-show style.",
        "An English gala-style program where a host bridges into a singer's chorus performance and the overall package clearly reads as a stage program.",
        "An English heritage-feature package where a guide introduces the background before a craftsperson demonstrates the process, and the clip should feel like a formal feature segment.",
        "An English music-program package where the host introduces the band and the shot then cuts to a short performance while program titling remains visible.",
    ]:
        specs.append(spec(prompt, "performance_or_culture_package", "zh" if prompt[0].isascii() is False else "en", "Talking", "multi_shot_sequence"))

    for prompt in [
        "复杂场景视频，一个中文未来城市新闻节目里主持人站在全息天气屏前播报火星殖民地天气，画面要明显是未来但仍像新闻节目。",
        "复杂场景视频，一个中文科幻课堂里老师在空间站教室解释重力训练，环境应少见但任务和角色仍清楚。",
        "复杂场景视频，一个中文虚构旅游节目中主持人介绍水下城市集市，画面应稀有但仍保持节目感。",
        "复杂场景视频，一个中文未来音乐栏目中主持人与机械伴奏者同台介绍新乐器，整体应明显是少见世界观下的节目片段。",
        "An English future-world program scene where a presenter reports the weather for a Mars colony in front of a holographic forecast display while the clip still reads as news.",
        "An English sci-fi classroom scene where a teacher explains gravity training inside a space-station classroom and the unusual world still keeps the educational task clear.",
        "An English fictional travel-show scene where the host introduces an underwater city market and the rare setting still reads as a structured travel segment.",
        "An English future-music program scene where a host and a robotic accompanist present a new instrument on stage in a clearly uncommon world setting.",
    ]:
        specs.append(spec(prompt, "future_or_rare_world_state", "zh" if prompt[0].isascii() is False else "en", "Talking", "single_view"))

    for prompt in [
        "复杂场景视频，一个中文三分屏新闻直播里中间主播、左下现场记者、右下评论员轮流发言，标题条和姓名条都要正确。",
        "复杂场景视频，一个中文画中画烹饪节目里主画面是主持人讲解，小窗是锅中细节，步骤标题也要同时存在。",
        "复杂场景视频，一个中文在线课堂布局里老师在上方讲题，下方两位学生分别回应和记笔记，布局关系必须清楚。",
        "复杂场景视频，一个中文远程访谈布局里左边主持人、右边嘉宾，中间下方再保留节目标题和互动提示，画面元素很多但都要成立。",
        "An English complex-layout scene where a three-panel news stream shows an anchor in the center, a field reporter at lower left, and an analyst at lower right, with correct titles and name strips.",
        "An English picture-in-picture cooking-show scene where the main frame shows the host while a small window shows the pan close-up and a step title remains visible.",
        "An English online-class layout where the teacher is on top and two students are below reacting differently, and the role structure should remain clear.",
        "An English remote-interview layout where the host is on the left, the guest is on the right, and a show title plus interaction reminder stay visible together.",
    ]:
        fmt = "picture_in_picture" if "画中画" in prompt or "picture-in-picture" in prompt.lower() else "split_screen_multi_scene_parallel"
        specs.append(spec(prompt, "complex_layout_multi_role", "zh" if prompt[0].isascii() is False else "en", "Talking", fmt))

    return specs


AVT_COMPLEX_SCENE_TEMPLATES = {
    "commercial_ad_scene": (
        "Judge the audio, video, visible text, and prompt together. Determine whether the final clip clearly realizes the requested commercial-ad scene rather than a generic presentation.",
        "Judge the audio, video, visible text, and prompt together. Determine whether the product, speaker role, and commercial packaging elements all appear together coherently.",
        "Judge the audio, video, visible text, and prompt together. Determine whether the clip avoids dropping one major ad component such as branding, product emphasis, or presenter delivery.",
    ),
    "task_oriented_program": (
        "Judge the audio, video, visible text, and prompt together. Determine whether the clip clearly realizes the requested task-oriented program structure rather than a generic talking scene.",
        "Judge the audio, video, visible text, and prompt together. Determine whether the requested task progression, program format, and visible overlays remain coherent together.",
        "Judge the audio, video, visible text, and prompt together. Determine whether the clip avoids losing one major task or format requirement while the scene progresses.",
    ),
    "performance_or_culture_package": (
        "Judge the audio, video, visible text, and prompt together. Determine whether the clip clearly realizes the requested culture or performance package rather than an ordinary stage or interview shot.",
        "Judge the audio, video, visible text, and prompt together. Determine whether host, guest or performer, and program packaging elements are all jointly present.",
        "Judge the audio, video, visible text, and prompt together. Determine whether the clip avoids dropping either the program structure or the performance or culture component.",
    ),
    "future_or_rare_world_state": (
        "Judge the audio, video, visible text, and prompt together. Determine whether the unusual future or rare-world setting is clearly realized while still keeping the requested task or format understandable.",
        "Judge the audio, video, visible text, and prompt together. Determine whether world-state cues, role identity, and format cues support each other coherently.",
        "Judge the audio, video, visible text, and prompt together. Determine whether the clip avoids collapsing into a generic ordinary-world scene or losing the requested rare setting.",
    ),
    "complex_layout_multi_role": (
        "Judge the audio, video, visible text, and prompt together. Determine whether the requested complex layout and multi-role structure are all clearly realized together.",
        "Judge the audio, video, visible text, and prompt together. Determine whether panels, labels, windows, and speaking roles all remain mutually consistent.",
        "Judge the audio, video, visible text, and prompt together. Determine whether the clip avoids layout confusion or dropping one whole component when many visible elements are required.",
    ),
}


def generate_metric(metric_name: str, subdir: str, specs: list[dict], templates: dict[str, tuple[str, ...]]) -> None:
    entries = make_entries(metric_name, specs, templates)
    write_json(PROMPT_ROOT / subdir / f"{metric_name}.json", entries)
    write_ledger(
        metric_name,
        specs,
        "Default to 3 questions per prompt; expand only if a later revision needs more.",
    )
    print(f"Wrote {metric_name}: {len(entries)} entries")


def main() -> int:
    generate_metric(
        "V_Identity_Consistency",
        "V",
        build_v_identity_specs(),
        V_IDENTITY_TEMPLATES,
    )
    generate_metric(
        "VT_Identity_Presentation",
        "VT",
        build_vt_identity_specs(),
        VT_IDENTITY_TEMPLATES,
    )
    generate_metric(
        "VT_Video_Format",
        "VT",
        build_vt_video_format_specs(),
        VT_FORMAT_TEMPLATES,
    )
    generate_metric(
        "VT_Semantic_Consistency",
        "VT",
        build_vt_semantic_specs(),
        VT_SEMANTIC_TEMPLATES,
    )
    generate_metric(
        "AVT_Subtitle_Consistency",
        "AVT",
        build_avt_subtitle_specs(),
        AVT_SUBTITLE_TEMPLATES,
    )
    generate_metric(
        "AVT_Multi_Speaker_Script",
        "AVT",
        build_avt_multi_speaker_specs(),
        AVT_MULTI_SPEAKER_TEMPLATES,
    )
    generate_metric(
        "AVT_Prompt_Length_Gap",
        "AVT",
        build_avt_length_gap_specs(),
        AVT_LENGTH_GAP_TEMPLATES,
    )
    generate_metric(
        "AVT_High_Constraint",
        "AVT",
        build_avt_high_constraint_specs(),
        AVT_HIGH_CONSTRAINT_TEMPLATES,
    )
    generate_metric(
        "AVT_Complex_Scene",
        "AVT",
        build_avt_complex_scene_specs(),
        AVT_COMPLEX_SCENE_TEMPLATES,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
