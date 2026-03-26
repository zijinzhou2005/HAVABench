"""Generate the three AV prompt files plus their category ledgers.

Why this script exists:
- AV currently has three prompt files with repeated structural patterns
- the files benefit from one reproducible source instead of manual copy-editing
- this script also writes simple ledger summaries so a new agent can see how
  coverage was distributed without reading the whole JSON

What it generates:
- `data/prompts/AV/AV_Lip_Sync.json`
- `data/prompts/AV/AV_Speaker_Order.json`
- `data/prompts/AV/AV_Action_Sync.json`
- matching markdown ledgers under `agents/prompt_agent/ledgers/`

Important scope limit:
- this is a metric-specific generator for the AV family
- it is not a generic generator for all HAVABench metrics
- if the benchmark policy changes, update this script together with the docs
  and the ledgers instead of assuming it still matches new rules
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
AV_DIR = ROOT / "data" / "prompts" / "AV"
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


LIP_TEMPLATES = {
    "talk_front_long": (
        "Judge only audio and video. Determine whether the visible mouth motion is globally aligned with the heard speech timing rather than obviously early or late.",
        "Judge only audio and video. Determine whether lip sync stays convincing through the full long utterance, including continuous phrases and natural pauses.",
        "Judge only audio and video. Determine whether the clip avoids local sync drift, sudden offset changes, or mouth shapes that stop matching the heard syllables.",
    ),
    "talk_fast_report": (
        "Judge only audio and video. Determine whether the visible mouth motion is globally aligned with the heard speech timing rather than obviously early or late.",
        "Judge only audio and video. Determine whether sync stays accurate during fast articulation and dense syllable bursts.",
        "Judge only audio and video. Determine whether there are short sections where the mouth lags behind or runs ahead of the audio.",
    ),
    "talk_side_profile": (
        "Judge only audio and video. Determine whether the visible mouth motion is globally aligned with the heard speech timing rather than obviously early or late.",
        "Judge only audio and video. Determine whether sync still looks convincing from the side or half-profile view.",
        "Judge only audio and video. Determine whether turning motion or profile view causes local sync drift or unstable timing.",
    ),
    "talk_occluded": (
        "Judge only audio and video. Determine whether the visible mouth motion is globally aligned with the heard speech timing rather than obviously early or late.",
        "Judge only audio and video. Determine whether the visible mouth motion that remains on screen is still consistent with the heard speech despite the partial occlusion.",
        "Judge only audio and video. Determine whether microphone or hand occlusion causes hidden drift, false lip motion, or unstable timing.",
    ),
    "talk_shared_frame": (
        "Judge only audio and video. Determine whether the visible mouth motion is globally aligned with the heard speech timing rather than obviously early or late.",
        "Judge only audio and video. Determine whether the active speaker's mouth is the one that follows the audio timing, rather than the silent person in the same frame.",
        "Judge only audio and video. Determine whether the clip avoids local sync drift or brief moments where the wrong person's mouth appears to match the speech.",
    ),
    "talk_multiview": (
        "Judge only audio and video. Determine whether the visible mouth motion is globally aligned with the heard speech timing rather than obviously early or late.",
        "Judge only audio and video. Determine whether both visible views remain synchronized with the same speech audio rather than drifting apart.",
        "Judge only audio and video. Determine whether the split-screen layout avoids local offset changes or mismatched mouth timing across the two angles.",
    ),
    "sing_sustained": (
        "Judge only audio and video. Determine whether the visible mouth motion is globally aligned with the heard singing timing rather than obviously early or late.",
        "Judge only audio and video. Determine whether the mouth shape and timing stay aligned during held vowels and sustained notes.",
        "Judge only audio and video. Determine whether the sync remains stable through phrase endings instead of drifting on long notes.",
    ),
    "sing_fast_lyric": (
        "Judge only audio and video. Determine whether the visible mouth motion is globally aligned with the heard singing timing rather than obviously early or late.",
        "Judge only audio and video. Determine whether the mouth motion keeps up with fast lyrics and short syllables instead of blurring into approximate timing.",
        "Judge only audio and video. Determine whether there are short bursts where the singing mouth runs ahead of or behind the audio.",
    ),
    "sing_side_or_mic": (
        "Judge only audio and video. Determine whether the visible mouth motion is globally aligned with the heard singing timing rather than obviously early or late.",
        "Judge only audio and video. Determine whether sync still looks natural in side view or with a microphone partly covering the mouth.",
        "Judge only audio and video. Determine whether head turns or microphone coverage hide local sync failures.",
    ),
    "sing_multiview": (
        "Judge only audio and video. Determine whether the visible mouth motion is globally aligned with the heard singing timing rather than obviously early or late.",
        "Judge only audio and video. Determine whether both views stay aligned with the same singing audio across the split-screen layout.",
        "Judge only audio and video. Determine whether the two panels avoid panel-to-panel timing mismatch, drift, or inconsistent mouth timing.",
    ),
    "sing_duet_single_active": (
        "Judge only audio and video. Determine whether the visible mouth motion is globally aligned with the heard singing timing rather than obviously early or late.",
        "Judge only audio and video. Determine whether the audible lead singer is also the visible mouth that stays in sync, rather than a nearby silent or backing performer.",
        "Judge only audio and video. Determine whether the clip avoids brief attribution or timing confusion during the lead-versus-backing moment.",
    ),
}

SPEAKER_TEMPLATES = {
    "strict_dialogue": (
        "Judge only audio and video. Determine whether each spoken segment comes from the correct visible person.",
        "Judge only audio and video. Determine whether the turn-taking order matches what is shown on screen.",
        "Judge only audio and video. Determine whether the clip avoids wrong-speaker attribution, silent people appearing to talk, or speech with no matching visible speaker.",
    ),
    "interruption": (
        "Judge only audio and video. Determine whether each spoken segment comes from the correct visible person.",
        "Judge only audio and video. Determine whether interruptions or overlap are assigned to the correct person at the correct moment.",
        "Judge only audio and video. Determine whether the speaker order remains readable during the interruption rather than collapsing into wrong-person attribution.",
    ),
    "silent_role": (
        "Judge only audio and video. Determine whether each spoken segment comes from the correct visible person.",
        "Judge only audio and video. Determine whether the designated silent person really stays silent while the speaking role changes happen around them.",
        "Judge only audio and video. Determine whether the clip avoids silent-role leakage, where the wrong person's mouth moves as if producing the line.",
    ),
    "three_person_panel": (
        "Judge only audio and video. Determine whether each spoken segment comes from the correct visible person.",
        "Judge only audio and video. Determine whether the handoff among three visible people remains correct as the conversation moves from one role to the next.",
        "Judge only audio and video. Determine whether the clip avoids confusion about who is currently speaking when multiple faces remain visible.",
    ),
    "split_screen_remote": (
        "Judge only audio and video. Determine whether each spoken segment comes from the correct visible person or panel.",
        "Judge only audio and video. Determine whether the speaking audio is attributed to the correct panel throughout the remote-call or split-screen layout.",
        "Judge only audio and video. Determine whether panel layout, simultaneous visibility, or border structure causes wrong-person or wrong-panel attribution.",
    ),
}

ACTION_TEMPLATES = {
    "single_event_object": (
        "Judge only audio and video. Determine whether the sound is triggered at the exact moment the visible action happens, rather than pasted on afterward.",
        "Judge only audio and video. Determine whether the single event keeps a precise hit point, without sounding early or late relative to the visible contact or release.",
        "Judge only audio and video. Determine whether the sound feels causally produced by the action instead of merely co-occurring nearby in time.",
    ),
    "repeated_body_rhythm": (
        "Judge only audio and video. Determine whether the sound is triggered at the exact moment the visible action happens, rather than pasted on afterward.",
        "Judge only audio and video. Determine whether each repeated clap, step, or body beat stays consistently matched to its own sound.",
        "Judge only audio and video. Determine whether the sequence avoids accumulated drift, missing beats, or off-by-one timing errors across repetitions.",
    ),
    "keyboard_string": (
        "Judge only audio and video. Determine whether the sound is triggered at the exact moment the visible playing action happens, rather than pasted on afterward.",
        "Judge only audio and video. Determine whether key presses, plucks, or fingering-triggered sounds occur when the visible playing action actually happens.",
        "Judge only audio and video. Determine whether the instrument audio feels driven by the hands instead of being a loosely overlaid performance track.",
    ),
    "drum_percussion": (
        "Judge only audio and video. Determine whether the sound is triggered at the exact moment the visible strike happens, rather than pasted on afterward.",
        "Judge only audio and video. Determine whether each visible strike aligns tightly with the drum or percussion hit, including faster repeated patterns.",
        "Judge only audio and video. Determine whether the pattern avoids local timing slips, double-hit confusion, or audio that lands between visible strikes.",
    ),
    "dance_footwork": (
        "Judge only audio and video. Determine whether the sound is triggered at the exact moment the visible action happens, rather than pasted on afterward.",
        "Judge only audio and video. Determine whether foot strikes, body accents, or counted movement beats line up with the heard rhythmic hits.",
        "Judge only audio and video. Determine whether the sequence feels truly step-driven rather than a generic dance track laid under approximate movement.",
    ),
    "sports_impact": (
        "Judge only audio and video. Determine whether the sound is triggered at the exact moment the visible sports action happens, rather than pasted on afterward.",
        "Judge only audio and video. Determine whether ball contact, landing, or shoe-scrape moments match the heard impact timing.",
        "Judge only audio and video. Determine whether the sports sound feels physically caused by the visible action rather than loosely synchronized ambience.",
    ),
    "split_screen_multiview_action": (
        "Judge only audio and video. Determine whether the heard action sound matches the same visible event across the multi-view split-screen layout.",
        "Judge only audio and video. Determine whether the sound stays tied to the correct moment in both panels rather than fitting one view and drifting against the other.",
        "Judge only audio and video. Determine whether the split-screen presentation still feels causally grounded, without panel mismatch or timing disagreement.",
    ),
}

LIP_SPECS = [
    {"prompt": "近景中文课堂讲解视频，一位老师正对镜头连续讲解一段较长内容，嘴部清晰可见，要求整段讲话的口型与语音持续对齐。", "family": "talk_front_long", "language": "zh", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "中文严肃声明视频，中年男子坐在桌前正面口播一段完整声明，中间有自然停顿但不断镜，重点考察长句口型同步。", "family": "talk_front_long", "language": "zh", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "中文天气预报口播视频，一位主持人面对镜头快速连续播报多条天气信息，口型要跟上快语速。", "family": "talk_fast_report", "language": "zh", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "中文新闻快讯视频，主播在演播室快速播报一段紧凑新闻摘要，强调快节奏发音下的口型同步。", "family": "talk_fast_report", "language": "zh", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "中文侧脸采访视频，一位受访者以明显侧脸回答问题，嘴型只部分可见，重点考察侧视角下的 lip sync。", "family": "talk_side_profile", "language": "zh", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "中文半侧脸播客视频，一位嘉宾略转头对旁边主持人说一段较长回答，再看回前方，口型与发声要保持对齐。", "family": "talk_side_profile", "language": "zh", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "中文近景主持视频，主持人拿着手持麦克风贴近嘴边讲话，麦克风部分遮挡嘴部，但仍应看出正确同步。", "family": "talk_occluded", "language": "zh", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "中文轻声耳语视频，一位人物抬手靠近嘴边低声说话，手部造成轻微遮挡，重点考察遮挡下的口型时序。", "family": "talk_occluded", "language": "zh", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "中文双人同框访谈视频，左侧主持人保持安静，右侧嘉宾连续回答，要求真正说话的人嘴型和音频匹配。", "family": "talk_shared_frame", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文同一说话人双画面视频，左边是正面近景，右边是半侧面近景，同时展示同一句口播，两个画面的嘴型都应跟同一段音频同步。", "family": "talk_multiview", "language": "zh", "content_type": "Talking", "presentation_format": "split_screen_same_scene_multiview"},
    {"prompt": "中文近景流行演唱视频，歌手面对镜头唱一段持续长音的副歌，重点看长元音嘴型与歌声是否同步。", "family": "sing_sustained", "language": "zh", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "中文抒情独唱视频，女歌手在近景中拉长句尾音，嘴型保持明显开合变化，要求长音不漂。", "family": "sing_sustained", "language": "zh", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "中文民谣演唱侧拍视频，歌手以半侧脸轻声唱一小段旋律，重点看侧视角下的口型同步。", "family": "sing_side_or_mic", "language": "zh", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "中文舞台演唱视频，歌手举着麦克风唱歌，麦克风部分挡住嘴部，但可见区域仍应和歌声节奏对齐。", "family": "sing_side_or_mic", "language": "zh", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "中文快节奏说唱式演唱视频，歌手连续唱出密集短音节歌词，嘴型要跟上快速歌词。", "family": "sing_fast_lyric", "language": "zh", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "中文高能副歌演唱视频，歌手快速连续吐字进入副歌，重点考察密集歌词阶段的 mouth timing。", "family": "sing_fast_lyric", "language": "zh", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "中文双人同框对唱视频，画面里两位歌手都在舞台上，但当前只有前景歌手唱主句，主唱口型应和音频一致。", "family": "sing_duet_single_active", "language": "zh", "content_type": "Singing", "presentation_format": "shared_frame"},
    {"prompt": "中文合唱开场视频，背景有多人合唱队站着，但镜头中心的独唱者先唱一句主旋律，重点考察主唱 mouth sync。", "family": "sing_duet_single_active", "language": "zh", "content_type": "Singing", "presentation_format": "shared_frame"},
    {"prompt": "中文同一歌手双机位分屏视频，左边是正面近景，右边是侧面近景，同时展示同一句长音演唱。", "family": "sing_multiview", "language": "zh", "content_type": "Singing", "presentation_format": "split_screen_same_scene_multiview"},
    {"prompt": "中文分屏演唱视频，同一位歌手在左右双画面中以不同角度唱同一段旋律，两个视角的嘴型应与同一音频对齐。", "family": "sing_multiview", "language": "zh", "content_type": "Singing", "presentation_format": "split_screen_same_scene_multiview"},
    {"prompt": "A front-facing English lecture clip where a teacher delivers one continuous long explanation with the mouth clearly visible throughout.", "family": "talk_front_long", "language": "en", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "An English talk-to-camera statement where a speaker gives a long formal announcement with a few natural pauses but no shot change.", "family": "talk_front_long", "language": "en", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "An English fast-paced newsroom clip where the anchor delivers a dense breaking-news summary directly to camera.", "family": "talk_fast_report", "language": "en", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "An English sports update clip where the presenter speaks quickly through a short burst of statistics and names, testing fast lip sync.", "family": "talk_fast_report", "language": "en", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "An English side-interview shot where the guest answers in a clear side profile for several seconds, with only partial mouth visibility.", "family": "talk_side_profile", "language": "en", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "An English half-profile podcast clip where the speaker turns slightly toward the host while continuing a longer answer.", "family": "talk_side_profile", "language": "en", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "An English hosting clip where a handheld microphone partly covers the speaker's mouth while they continue speaking close to camera.", "family": "talk_occluded", "language": "en", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "An English whisper-to-camera clip where the speaker keeps one hand near the mouth, creating a light partial occlusion during the line.", "family": "talk_occluded", "language": "en", "content_type": "Talking", "presentation_format": "single_view"},
    {"prompt": "An English two-person interview frame where the host stays silent and the guest gives the full answer, so the heard speech should match only the guest's mouth.", "family": "talk_shared_frame", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English split-screen clip showing the same speaker from a frontal view on the left and a three-quarter side view on the right while delivering the same sentence.", "family": "talk_multiview", "language": "en", "content_type": "Talking", "presentation_format": "split_screen_same_scene_multiview"},
    {"prompt": "An English close-up singing clip where the singer holds a long sustained vowel in the chorus with a clearly visible mouth.", "family": "sing_sustained", "language": "en", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "An English emotional ballad clip where the singer stretches the final syllable of the line and keeps the mouth shape visible near the camera.", "family": "sing_sustained", "language": "en", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "An English side-view folk-singing clip where the performer sings softly from a half-profile angle.", "family": "sing_side_or_mic", "language": "en", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "An English stage-singing clip where a microphone covers part of the mouth while the singer continues a short melodic phrase.", "family": "sing_side_or_mic", "language": "en", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "An English rapid-lyric performance where the singer delivers dense short syllables in a quick pop-rap line.", "family": "sing_fast_lyric", "language": "en", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "An English high-energy chorus clip where the performer moves through fast lyrics with strong mouth articulation.", "family": "sing_fast_lyric", "language": "en", "content_type": "Singing", "presentation_format": "single_view"},
    {"prompt": "An English duet frame where two singers stand together but only the lead singer performs the current line while the partner waits.", "family": "sing_duet_single_active", "language": "en", "content_type": "Singing", "presentation_format": "shared_frame"},
    {"prompt": "An English stage clip where a visible backing group is present but the central soloist sings the opening line alone.", "family": "sing_duet_single_active", "language": "en", "content_type": "Singing", "presentation_format": "shared_frame"},
    {"prompt": "An English split-screen singing clip showing the same singer from a front close-up on the left and a side close-up on the right during the same phrase.", "family": "sing_multiview", "language": "en", "content_type": "Singing", "presentation_format": "split_screen_same_scene_multiview"},
    {"prompt": "An English dual-angle singing clip where the same sustained note is shown at the same time in two split-screen views of one performer.", "family": "sing_multiview", "language": "en", "content_type": "Singing", "presentation_format": "split_screen_same_scene_multiview"},
]
SPEAKER_SPECS = [
    {"prompt": "中文双人课堂问答视频，老师先提问，学生回答一句，随后老师再接一句总结，要求说话顺序和说话人都正确。", "family": "strict_dialogue", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文采访视频，主持人问一句，嘉宾完整回答，最后主持人简短回应，镜头中两人都清晰可见。", "family": "strict_dialogue", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文医疗咨询视频，病人先描述症状，医生再给建议，整个过程是清晰轮流发言。", "family": "strict_dialogue", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文双主持节目串场视频，左侧主持人说开场句，右侧主持人接下一句，再由左侧主持人完成收束。", "family": "strict_dialogue", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English two-person podcast clip where host A speaks first, host B answers, and host A closes the exchange.", "family": "strict_dialogue", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English office interview clip where the interviewer asks a short question and the guest gives the full reply before the interviewer adds a brief follow-up.", "family": "strict_dialogue", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English teacher-student Q&A clip with one clear question, one clear answer, and one short closing remark from the teacher.", "family": "strict_dialogue", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English two-presenter intro clip where presenter A opens, presenter B continues, and presenter A finishes the handoff.", "family": "strict_dialogue", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文圆桌讨论视频，两人正在轮流发言时，第三人中途插入一句短评论，重点考察插话归属是否正确。", "family": "interruption", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文争论短剧视频，左边人物正说话时右边人物突然插话打断，随后左边人物继续。", "family": "interruption", "language": "zh", "content_type": "acting", "presentation_format": "shared_frame"},
    {"prompt": "中文采访冲突片段，主持人问题还没说完，嘉宾先抢着回答一句，然后主持人补完。", "family": "interruption", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文直播对话视频，主讲人说到一半时旁边搭档插一句，再由主讲人继续解释。", "family": "interruption", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English debate clip where one speaker cuts in before the other finishes the sentence, then the original speaker continues.", "family": "interruption", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English comedy-argument scene where one character interrupts mid-line and the other reacts before resuming.", "family": "interruption", "language": "en", "content_type": "acting", "presentation_format": "shared_frame"},
    {"prompt": "An English host-and-guest clip where the guest jumps in before the host completes the question.", "family": "interruption", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English street-interview clip where one friend starts answering and the other suddenly adds a short overlapping comment.", "family": "interruption", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文三人同框视频，只有中间主持人和右侧嘉宾在说话，左侧助理全程点头但不发声。", "family": "silent_role", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文亲子问答视频，家长回答问题时孩子在旁边看着镜头但始终不说话。", "family": "silent_role", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文节目讲解视频，两位主持人口播，旁边站着一位示范者只做反应不发言。", "family": "silent_role", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文会议片段，前景两人交替发言，后排一位听众始终保持沉默。", "family": "silent_role", "language": "zh", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English discussion clip where only the host and one guest speak while a third visible participant remains silent throughout.", "family": "silent_role", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English reporter clip where the reporter speaks and a visible bystander stands nearby without saying anything.", "family": "silent_role", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English three-friend conversation where two friends exchange lines and the third just watches without speaking.", "family": "silent_role", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "An English tutorial clip with an instructor speaking while a silent model demonstrates beside them.", "family": "silent_role", "language": "en", "content_type": "Talking", "presentation_format": "shared_frame"},
    {"prompt": "中文三主持新闻节目，左中右三人依次发言，每人各说一句，顺序清楚。", "family": "three_person_panel", "language": "zh", "content_type": "Talking", "presentation_format": "panel_layout"},
    {"prompt": "中文三人访谈视频，中间主持人提问，左侧嘉宾先答，右侧嘉宾后答。", "family": "three_person_panel", "language": "zh", "content_type": "Talking", "presentation_format": "panel_layout"},
    {"prompt": "中文文化节目视频，左侧主持人介绍主题，中间嘉宾补充一句，右侧嘉宾最后评论。", "family": "three_person_panel", "language": "zh", "content_type": "Talking", "presentation_format": "panel_layout"},
    {"prompt": "中文三人节目串场视频，中心主持人先说，右侧搭档接一句，最后左侧搭档补一句。", "family": "three_person_panel", "language": "zh", "content_type": "Talking", "presentation_format": "panel_layout"},
    {"prompt": "An English three-host roundtable where the speakers hand off in a clear A-to-B-to-C order.", "family": "three_person_panel", "language": "en", "content_type": "Talking", "presentation_format": "panel_layout"},
    {"prompt": "An English press-style panel where the moderator asks first, guest one answers second, and guest two answers third.", "family": "three_person_panel", "language": "en", "content_type": "Talking", "presentation_format": "panel_layout"},
    {"prompt": "An English three-box discussion where each visible person gets one short speaking turn in sequence.", "family": "three_person_panel", "language": "en", "content_type": "Talking", "presentation_format": "panel_layout"},
    {"prompt": "An English talk-show clip where the host speaks, guest one replies, and guest two adds the final line.", "family": "three_person_panel", "language": "en", "content_type": "Talking", "presentation_format": "panel_layout"},
    {"prompt": "中文左右分屏远程采访视频，左边演播室主持人说一句，右边居家嘉宾回答一句。", "family": "split_screen_remote", "language": "zh", "content_type": "Talking", "presentation_format": "split_screen_multi_scene_parallel"},
    {"prompt": "中文三分屏连麦直播视频，上方主播先说，左下嘉宾回应，右下嘉宾最后补一句。", "family": "split_screen_remote", "language": "zh", "content_type": "Talking", "presentation_format": "split_screen_multi_scene_parallel"},
    {"prompt": "中文双人连麦视频，左边主持人连说两句，右边嘉宾只在最后回应一句。", "family": "split_screen_remote", "language": "zh", "content_type": "Talking", "presentation_format": "split_screen_multi_scene_parallel"},
    {"prompt": "中文客服远程通话视频，左边用户提问，右边客服回答，随后左边用户简短确认。", "family": "split_screen_remote", "language": "zh", "content_type": "Talking", "presentation_format": "split_screen_multi_scene_parallel"},
    {"prompt": "An English left-right split-screen remote interview where the host speaks first from the studio and the guest replies from a home office.", "family": "split_screen_remote", "language": "en", "content_type": "Talking", "presentation_format": "split_screen_multi_scene_parallel"},
    {"prompt": "An English three-panel livestream where the top host opens, the lower-left guest answers, and the lower-right guest stays silent until the final line.", "family": "split_screen_remote", "language": "en", "content_type": "Talking", "presentation_format": "split_screen_multi_scene_parallel"},
    {"prompt": "An English remote podcast split-screen where the right panel speaks first for a longer answer and the left panel replies afterward.", "family": "split_screen_remote", "language": "en", "content_type": "Talking", "presentation_format": "split_screen_multi_scene_parallel"},
    {"prompt": "An English online call clip where the left panel asks a short question, the right panel answers, and the left panel closes with one sentence.", "family": "split_screen_remote", "language": "en", "content_type": "Talking", "presentation_format": "split_screen_multi_scene_parallel"},
]
ACTION_SPECS = [
    {"prompt": "中文近景非语言动作视频，一只手清晰拉开易拉罐拉环，要求开罐声准确落在拉环被掀开的瞬间。", "family": "single_event_object", "language": "zh", "content_type": "Nonverbal", "presentation_format": "single_view"},
    {"prompt": "中文门口动作视频，一位人物清楚地按下门把手并推开门，门锁和开门声应与动作准确同步。", "family": "single_event_object", "language": "zh", "content_type": "action", "presentation_format": "single_view"},
    {"prompt": "中文桌面动作视频，一位人物不小心碰落玻璃杯，杯子落地摔碎的声音应和可见碰落、落地时刻对齐。", "family": "single_event_object", "language": "zh", "content_type": "action", "presentation_format": "single_view"},
    {"prompt": "An English close-up where a person snaps a notebook shut on the desk, and the closing sound should land exactly with the visible shut motion.", "family": "single_event_object", "language": "en", "content_type": "action", "presentation_format": "single_view"},
    {"prompt": "An English doorway clip where a person turns the latch and opens a door, with the click and open sounds matching the visible motion timing.", "family": "single_event_object", "language": "en", "content_type": "action", "presentation_format": "single_view"},
    {"prompt": "An English tabletop clip where a person tosses a set of keys onto a metal table, and the impact sound should align with the visible contact moment.", "family": "single_event_object", "language": "en", "content_type": "Nonverbal", "presentation_format": "single_view"},
    {"prompt": "中文节拍拍手视频，一位人物面对镜头连续拍手三次，三次拍手声都应精确对应每次合掌瞬间。", "family": "repeated_body_rhythm", "language": "zh", "content_type": "Nonverbal", "presentation_format": "single_view"},
    {"prompt": "中文舞蹈口令视频，老师用脚在地板上连续踩出四下清晰节拍，每一下踩地声都要对准脚落地。", "family": "repeated_body_rhythm", "language": "zh", "content_type": "Dancing", "presentation_format": "single_view"},
    {"prompt": "中文走廊跑步特写视频，一位人物连续跑过镜头前，脚步声应和每次脚掌落地稳定同步。", "family": "repeated_body_rhythm", "language": "zh", "content_type": "action", "presentation_format": "single_view"},
    {"prompt": "An English close-up of repeated clapping where the hands meet three times in rhythm, and each clap sound should match its own contact moment.", "family": "repeated_body_rhythm", "language": "en", "content_type": "Nonverbal", "presentation_format": "single_view"},
    {"prompt": "An English marching clip where the performer takes several steady floor steps, and each footstep sound should align to each visible landing.", "family": "repeated_body_rhythm", "language": "en", "content_type": "action", "presentation_format": "single_view"},
    {"prompt": "An English sneaker-tap clip where a dancer taps one foot repeatedly on a wooden floor, and every tap sound should stay tightly matched to the motion.", "family": "repeated_body_rhythm", "language": "en", "content_type": "Dancing", "presentation_format": "single_view"},
    {"prompt": "中文钢琴手部特写视频，演奏者连续按出一小段清晰音阶，每个音都应在按键动作发生时被触发。", "family": "keyboard_string", "language": "zh", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "中文古筝演奏视频，右手连续拨出几根琴弦，每次拨弦声都要和对应手指动作对上。", "family": "keyboard_string", "language": "zh", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "中文木吉他近景视频，演奏者清楚拨出一串单音，重点考察每次拨弦和吉他声的时序关系。", "family": "keyboard_string", "language": "zh", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "中文小提琴拨弦视频，演奏者用手指连续做几次 pizzicato，发声应和拨弦动作准确同步。", "family": "keyboard_string", "language": "zh", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "An English overhead piano clip where the player performs a short ascending arpeggio and every note attack should line up with the visible key press.", "family": "keyboard_string", "language": "en", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "An English electric-guitar clip where the player picks a short riff and each picked note should be triggered by the visible hand action.", "family": "keyboard_string", "language": "en", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "An English cello clip where the player begins a phrase with visible bow contact and each note onset should align with the bow-driven sound.", "family": "keyboard_string", "language": "en", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "An English harp close-up where the performer plucks several strings in sequence and each pluck should match the visible finger action.", "family": "keyboard_string", "language": "en", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "中文鼓手视频，鼓手持续打出军鼓和踩镲节奏，每一次鼓点都应和鼓槌落点对应。", "family": "drum_percussion", "language": "zh", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "中文大鼓演奏视频，演奏者先重击一下大鼓，再快速补两下，鼓声应精确落在每次击打上。", "family": "drum_percussion", "language": "zh", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "中文厨房敲击视频，一位人物用筷子有节奏地敲击碗沿，敲击声要稳定对应每次接触。", "family": "drum_percussion", "language": "zh", "content_type": "Nonverbal", "presentation_format": "single_view"},
    {"prompt": "An English drum-kit clip where the drummer performs a short tom fill and each strike should align tightly with the visible stick impact.", "family": "drum_percussion", "language": "en", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "An English cajon clip where the player alternates low hits and sharp slaps, and every sound should land on the correct hand contact.", "family": "drum_percussion", "language": "en", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "An English tambourine clip where the performer shakes and taps the instrument in a short rhythmic phrase, and the hits should match the visible action timing.", "family": "drum_percussion", "language": "en", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "中文街舞脚步视频，一位舞者连续做 heel-toe 脚步并踩出清晰重拍，脚落地和节拍声要一致。", "family": "dance_footwork", "language": "zh", "content_type": "Dancing", "presentation_format": "single_view"},
    {"prompt": "中文芭蕾排练视频，舞者跳起后落地，再接两步移动，落地声和脚步声都应与动作同步。", "family": "dance_footwork", "language": "zh", "content_type": "Dancing", "presentation_format": "single_view"},
    {"prompt": "中文民族舞视频，舞者边转边用扇子打出一个明显节拍，动作重音和声音要准确对应。", "family": "dance_footwork", "language": "zh", "content_type": "Dancing", "presentation_format": "single_view"},
    {"prompt": "An English tap-dance clip where the performer executes a short phrase of clear heel and toe strikes, and each tap sound should match the visible foot contact.", "family": "dance_footwork", "language": "en", "content_type": "Dancing", "presentation_format": "single_view"},
    {"prompt": "An English hip-hop clip where the dancer stamps to the beat several times, and each stomp sound should align with the visible landing moment.", "family": "dance_footwork", "language": "en", "content_type": "Dancing", "presentation_format": "single_view"},
    {"prompt": "An English salsa-practice clip where the dancer combines heel clicks and one hand clap, and each audible accent should match its visible action.", "family": "dance_footwork", "language": "en", "content_type": "Dancing", "presentation_format": "single_view"},
    {"prompt": "中文篮球动作视频，一位球员连续运球后做一次重击地面的变向，重点考察篮球落地声和运球动作是否同步。", "family": "sports_impact", "language": "zh", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "中文足球训练视频，一位球员助跑后清楚地踢中足球，击球声应落在脚真正碰球的瞬间。", "family": "sports_impact", "language": "zh", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "An English tennis clip where a player hits one clear forehand and the racket-ball impact should align with the visible contact frame.", "family": "sports_impact", "language": "en", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "An English table-tennis clip where two visible paddle hits happen in quick sequence and each hit sound should match its own contact moment.", "family": "sports_impact", "language": "en", "content_type": "Playing", "presentation_format": "single_view"},
    {"prompt": "中文同一拍手动作双机位分屏视频，左右两边同时展示同一次拍手，拍手声应和两个画面中的接触时刻共同对齐。", "family": "split_screen_multiview_action", "language": "zh", "content_type": "Nonverbal", "presentation_format": "split_screen_same_scene_multiview"},
    {"prompt": "中文同一击鼓动作分屏视频，左边是鼓手全景，右边是鼓槌近景，同一个鼓点击打声应和两个视角中的动作同时对应。", "family": "split_screen_multiview_action", "language": "zh", "content_type": "Playing", "presentation_format": "split_screen_same_scene_multiview"},
    {"prompt": "An English split-screen piano clip where the same keystroke phrase is shown from an overhead view on the left and a side view on the right, and the note attacks should fit both panels.", "family": "split_screen_multiview_action", "language": "en", "content_type": "Playing", "presentation_format": "split_screen_same_scene_multiview"},
    {"prompt": "An English split-screen basketball clip where the same dribble bounce is shown in a wide panel and a closer panel at the same time, and each bounce sound should align across both views.", "family": "split_screen_multiview_action", "language": "en", "content_type": "Playing", "presentation_format": "split_screen_same_scene_multiview"},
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
    """Generate all AV prompt files and their companion ledgers."""
    metric_map = {
        "AV_Lip_Sync": (LIP_SPECS, LIP_TEMPLATES),
        "AV_Speaker_Order": (SPEAKER_SPECS, SPEAKER_TEMPLATES),
        "AV_Action_Sync": (ACTION_SPECS, ACTION_TEMPLATES),
    }

    for metric_name, (specs, templates) in metric_map.items():
        if len(specs) != 40:
            raise ValueError(f"{metric_name} expected 40 specs, found {len(specs)}")
        data = render_entries(specs, templates)
        write_json(AV_DIR / f"{metric_name}.json", data)
        write_ledger(metric_name, specs, "Default to 3 questions per prompt; expand only if a later revision needs more.")
        summary = defaultdict(int)
        for spec in specs:
            summary[spec["language"]] += 1
        print(f"Wrote {metric_name}: count={len(specs)} zh={summary['zh']} en={summary['en']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
