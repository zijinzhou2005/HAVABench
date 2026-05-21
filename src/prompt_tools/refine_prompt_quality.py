"""Refine HAVABench prompt JSONs.

This script keeps the runtime JSON schema unchanged while improving prompt
specificity, removing exact duplicate base prompts, and preserving the paired
T2V/TI2V ordering convention.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path


ROOT = Path("data/prompts")

SCENES = [
    ("teacher", "blue cardigan and glasses", "bright classroom", "medium shot", "green marker", "whiteboard magnets and a wooden lectern", "turns toward the board and points to one area"),
    ("doctor", "white coat with a stethoscope", "clinic examination room", "medium close-up", "blue clipboard", "exam lamp and medicine shelf", "checks the clipboard and looks back to camera"),
    ("fitness coach", "black tracksuit", "small gym", "wide medium shot", "red resistance band", "exercise mat, dumbbell rack, and wall mirror", "demonstrates a controlled stretch"),
    ("museum guide", "navy blazer", "quiet sculpture gallery", "medium shot", "small flashlight pointer", "marble bust, pedestal label area, and warm spotlights", "gestures from the sculpture to the visitor path"),
    ("chef", "striped apron", "home kitchen", "over-the-counter shot", "wooden spatula", "cutting board, saucepan, and tiled backsplash", "slides a bowl forward and stirs once"),
    ("field reporter", "yellow rain jacket", "rainy street corner", "front-facing news shot", "handheld microphone", "bus stop sign, wet pavement, and umbrella stand", "raises the microphone and glances toward traffic"),
    ("engineer", "gray work shirt and safety glasses", "robotics workbench", "side medium shot", "small circuit board", "soldering mat, tool rack, and desk lamp", "lifts the circuit board and points at a connector"),
    ("student creator", "green hoodie", "dorm desk setup", "selfie-style shot", "silver laptop", "desk lamp, sticky notes, and bookshelf", "leans toward the camera and taps the laptop"),
    ("violinist", "black rehearsal shirt", "music practice room", "waist-up shot", "violin bow", "music stand, acoustic panels, and instrument case", "raises the bow and plays a short phrase"),
    ("bookstore owner", "brown apron", "narrow bookstore aisle", "medium shot", "stack of paperbacks", "price tags, shelf ladder, and reading lamp", "places one book on the display table"),
    ("fire-safety instructor", "dark training jacket", "outdoor training yard", "medium-wide shot", "red safety cone", "hose reel, metal gate, and warning sign frame", "steps beside the cone and signals left"),
    ("podcast host", "cream sweater and headphones", "small podcast booth", "two-thirds close-up", "table microphone", "foam wall panels, mixer lights, and coffee cup", "leans toward the microphone and turns one knob"),
    ("train conductor", "navy uniform cap", "station platform", "medium shot", "pocket timetable", "yellow safety line, train door, and platform clock", "checks the timetable and lifts one hand"),
    ("lab scientist", "white lab coat and purple gloves", "biology lab bench", "medium close-up", "clear sample tube", "tube rack, microscope, and blue labels", "places the tube into a rack"),
    ("dance instructor", "red warm-up jacket", "mirror dance studio", "full-body shot", "portable speaker", "mirror wall, floor tape, and ballet barre", "marks two beats and sweeps one arm upward"),
    ("barista", "black apron", "small cafe counter", "counter-level shot", "metal milk pitcher", "espresso machine, menu board area, and cup stack", "sets the pitcher down and wipes the counter"),
]

ZH_LINES = [
    '今天先把重点讲清楚，剩下的细节我们稍后再补。',
    '请看我手里的这个物品，它会在后面的动作里用到。',
    '这一步很简单，但需要把顺序做对。',
    '我会先说明背景，再演示具体动作。',
    '如果听不清楚，请注意我接下来重复的关键词。',
    '现在保持这个姿势，然后慢慢转向左边。',
    '屏幕上的文字不要变，等我说完再切换。',
    '这个场景的关键是人物和背景都要稳定。',
    '第一步检查位置，第二步确认声音，第三步开始。',
    '请记住这个数字，四七二九，稍后我会再说一遍。',
]
EN_LINES = [
    "Please check the camera before we start recording.",
    "The device is ready, and we can start recording now.",
    "Hold this pose, and start moving when I count to three.",
    "The visible label is important, so it should not disappear.",
    "Start with the question, then write the known numbers in one line.",
    "Move the microphone closer if the voice sounds too quiet.",
    "First point to the object, then explain why it matters.",
    "Keep the background stable while the action continues.",
    "The final step is simple, but the order must stay correct.",
    "Read the number seven four two nine without changing any digit.",
]
RECALL_ZH = [
    '订单号是 4729，预约时间是周三下午三点。',
    '请先打开蓝色文件夹，再点击右上角的确认按钮。',
    '项目名称是 HAVABench，截止日期是五月二十八日。',
    '把温度调到二十四度，然后等待三十秒。',
    '会议室在东楼三层，门牌号是 B-317。',
    '第一步备份数据，第二步检查日志，第三步重启服务。',
    '联系人叫林雨晨，电话号码后四位是 2086。',
    '请完整读出这句话，不要省略任何数字或标点。',
    '实验样本编号是 ZH-204，保存盒在第五层架子上。',
    '高铁 G217 八点四十五分发车，请从六号口进站。',
    '密码提示是冬日枫叶，不是冬日市场。',
    '请按顺序读出红色相机、蓝色线缆、绿色记号笔。',
    '发票总额是一千二百八十六元，其中包含配送费。',
    '五零二房间从十点半到十一点留给 C 组使用。',
    '紧急联系人号码的最后四位是六一九四。',
    '只重复这一句话：打开包装之前先检查标签。',
]
RECALL_EN = [
    "The access code is 4729, and the meeting starts at three fifteen.",
    "Open the blue folder first, then press the confirm button in the upper right corner.",
    "The project name is HAVABench, and the deadline is May twenty eighth.",
    "Set the temperature to twenty four degrees and wait for thirty seconds.",
    "The room is East Building level three, door B three seventeen.",
    "First back up the data, second check the logs, third restart the service.",
    "The contact is Mira Chen, and the last four digits are two zero eight six.",
    "Read this sentence exactly without skipping any number or punctuation mark.",
    "The lab sample ID is ZH-204, and the storage box is on shelf five.",
    "Train G217 leaves at 08:45, and passengers should enter through gate six.",
    "The password hint is winter maple, not winter market.",
    "Please say the phrase red camera, blue cable, green marker in this order.",
    "The invoice total is 1,286 yuan, including the delivery fee.",
    "Room 502 is reserved for Group C from ten thirty to eleven.",
    "The emergency contact number ends with 6 1 9 4.",
    "Repeat only this sentence: check the label before opening the package.",
]
VISIBLE_TEXTS = ['安全出口', '第三步', '东门入口', '直播中', '实验记录', 'TODAY MENU', 'DO NOT TOUCH', 'LAB NOTES', 'WEATHER', 'LIVE Q&A', 'PLAYER 02', 'BUILD PASS', 'CHECKLIST', 'EXIT A3', 'STATUS OK', 'SCORE 1280']
FORMAT_TEXTS = {
    "weather_forecast": ["WEATHER 24C", "RAIN 5 PM", "WIND LEVEL 3", "SUNNY WEEKEND"],
    "news_broadcast": ["BREAKING UPDATE", "CITY NEWS", "LIVE REPORT", "SPECIAL COVERAGE"],
    "vlog_update": ["DAY 07 VLOG", "MORNING CHECK", "NEW ROUTINE", "TRAVEL NOTE"],
    "interview_segment": ["GUEST INTERVIEW", "LIVE Q&A", "HOST DESK", "TWO VOICES"],
    "dance_or_fitness_tutorial": ["STEP ONE", "COUNT 1-2-3", "KEEP BALANCE", "REPEAT SLOWLY"],
    "commercial_or_sports_commentary": ["FINAL PLAY", "NEW RELEASE", "SCORE 12-10", "LIMITED OFFER"],
}
UI_TEXTS = {
    "game_hud": ["HP 82", "QUEST: FIND GATE", "SKILL READY", "PLAYER 02"],
    "live_stream_overlay": ["LIVE Q&A", "GIFT x12", "PINNED COMMENT", "VIEWERS 8.2K"],
    "phone_app_interface": ["TASK READY", "SYNC ON", "PAYMENT OK", "NEW MESSAGE"],
    "video_player_or_presentation": ["SLIDE 03", "PLAYING NOW", "LESSON TITLE", "00:18 / 01:00"],
    "coding_ide_terminal": ["BUILD PASS", "RUNNING TESTS", "main.py", "COMMIT OK"],
    "dashboard_chart_screen": ["STATUS OK", "SALES +12%", "CPU 48%", "RAIN INDEX"],
}
LANGS = [
    ('Mandarin Chinese', '今天先把重点讲清楚，剩下的细节我们稍后再补。'),
    ('English', 'Please check the camera before we start recording.'),
    ('Cantonese', '今日我哋先讲清楚重点，其他细节迟啲再补。'),
    ('French', 'Bonjour, je vais expliquer le point principal avec des mots simples.'),
    ('German', 'Bitte stellen Sie das Mikrofon etwas näher an den Sprecher.'),
    ('Spanish', 'Hoy vamos a revisar los detalles importantes paso a paso.'),
    ('Japanese', '今日は大事な点を先に説明します。'),
    ('Korean', '오늘은 중요한 내용을 먼저 설명하겠습니다.'),
    ('Mandarin with Sichuan accent', '这个步骤很简单，但是顺序一定要弄清楚。'),
    ('English-Mandarin code-switching', 'Please check 这个位置 first, then we start recording.'),
]
TI_PREFIX = "Use the provided reference image as the visual starting point. Preserve the main subject, outfit, key props, background layout, and overall composition from the image, then animate it according to the following request: "
FREE_SPEECH = "__FREE_SCENE_SPEECH__"
AT3_METRIC = "AT3_Contextual_Speech_Appropriateness"
AT3_ALIASES = {
    "concept_explanation": "street_interview_answer",
    "personal_story": "weather_forecast_brief",
    "scene_description": "classroom_or_tutorial_explanation",
    "argument_opinion": "field_report_update",
    "process_tutorial": "service_or_product_pitch",
    "creative_speculation": "casual_vlog_commentary",
}


def family_alias(metric, fam):
    if metric in {AT3_METRIC, "AT3_Spoken_Content_Richness"}:
        return AT3_ALIASES.get(fam, fam)
    return fam


def pick(seq, idx):
    return seq[(idx - 1) % len(seq)]


def article_for(phrase):
    return "an" if phrase[:1].lower() in {"a", "e", "i", "o", "u"} else "a"


def place_phrase(sc):
    return f"{article_for(sc['place'])} {sc['place']}"


def scene(idx):
    role, outfit, place, shot, prop, anchors, action = pick(SCENES, idx)
    place_article = article_for(place)
    shot_article = article_for(shot)
    visual = f"a {role} wearing {outfit} in {place_article} {place}, framed as {shot_article} {shot}, with a {prop} and visible anchors including {anchors}."
    return {"role": role, "outfit": outfit, "place": place, "shot": shot, "prop": prop, "anchors": anchors, "action": action, "visual": visual}


def line(lang, idx):
    return pick(ZH_LINES if lang == "zh" else EN_LINES, idx)


def recall(lang, idx):
    return pick(RECALL_ZH if lang == "zh" else RECALL_EN, idx)


def rich_spoken_response(fam, sc, lang):
    if lang == "zh":
        return {
            "concept_explanation": "这个道具有用，是因为它能把关键步骤变得更直观。比如我先指给大家看，再解释原因，观众就不容易漏掉重点。",
            "personal_story": "今天早上我差点忘了带这个道具，到现场以后才发现它刚好能解决问题。那一刻我才意识到，小工具也会改变一天的节奏。",
            "scene_description": "这个场景里最明显的是前景人物和几个固定的背景物件，空间层次很清楚。背景声音不吵，能让人注意到正在发生的动作。",
            "argument_opinion": "我认为新手应该先练习使用这个道具，因为它能降低动作难度，也方便发现错误。不过一开始不要追求速度，先把顺序做稳定。",
            "process_tutorial": "第一步先观察道具的位置，第二步慢慢完成动作，第三步检查结果是否和目标一致。每一步都做清楚，整体就不会乱。",
            "creative_speculation": "如果这个场景里的道具可以互动，它会根据人的动作改变提示。这样场景不只是背景，而会主动帮助人完成任务。",
        }[fam]
    return {
        "concept_explanation": f"The {sc['prop']} matters because it makes the key step visible. For example, I can point to it first, explain the reason next, and help the viewer follow the whole action.",
        "personal_story": f"This morning I almost forgot the {sc['prop']}, and only noticed it after arriving at the {sc['place']}. It turned a rushed moment into a simple, organized task.",
        "scene_description": f"The {sc['place']} is defined by {sc['anchors']}, which gives the space a clear layout. The subject stands in the foreground, so the action is easy to follow.",
        "argument_opinion": f"Beginners should practice with the {sc['prop']} first because it makes mistakes easier to see. The only caution is to move slowly before trying to add speed.",
        "process_tutorial": f"First, check where the {sc['prop']} is placed. Second, complete the motion slowly. Third, compare the result with the goal before moving on.",
        "creative_speculation": f"If the {sc['prop']} in this {sc['place']} became interactive, it could respond to the person's movement. The scene would become a guide rather than just a background.",
    }[fam]


def no_text():
    return "No captions, subtitles, logos, watermarks, or unrelated readable text."


def visible_clause(text):
    return f'Visible text requirement: the video must clearly show the exact text "{text}" in the scene, readable and stable.'


def audio(lang, style="natural speech"):
    base = "Mandarin speech" if lang == "zh" else "English speech"
    return f"{base}, {style}, with scene-appropriate room tone"


def fmt(core):
    line_text = core.get("line")
    if line_text == FREE_SPEECH:
        speech = "The speaker should deliver short scene-appropriate speech, but no exact wording is prescribed."
    elif line_text and " says:" in line_text and ";" in line_text:
        speech = f"Dialogue sequence: {line_text}"
    else:
        speech = f'The speaker says "{line_text}".' if line_text else "No spoken dialogue is required."
    parts = [core["visual"], core["body"], speech, core["text_clause"], f'Audio: {core["audio"]}.']
    return " ".join(x for x in parts if x).replace("..", ".")


def body(metric, fam, sc, idx, lang):
    ln = line(lang, idx)
    aud = audio(lang)
    txt = None
    visual = sc["visual"]
    if metric == "A1_Speech_Naturalness":
        cond = {
            "clean_daily_talking": "clean close-mic daily speech at a calm pace",
            "professional_explainer": "clear professional explainer speech with measured emphasis",
            "self_recorded_media": "self-recorded phone-style speech with mild room tone but no distortion",
            "mild_ambient_talking": "foreground speech with light cafe ambience kept below the voice",
            "speaker_style_variety": "natural speech matching the speaker persona and age impression",
            "structured_sentence_flow": "structured multi-clause speech with clear pauses between clauses",
            "whisper_and_low_volume": "soft close-range speech at reduced volume while words remain easy to follow",
            "far_field_room_speech": "moderate room-distance speech with slightly lower volume but no severe masking",
            "echo_reverberant_space": "speech with light room reverberation while articulation stays clear",
            "outdoor_wind_and_weather": "foreground speech with very light outdoor ambience kept below the voice",
            "overlap_and_crowd_interference": "one foreground voice with mild background chatter kept secondary",
            "emotional_or_extreme_rate": "slightly emotional or moderately fast speech that remains controlled and understandable",
        }[fam]
        return visual, f"The clip tests speech quality under {cond}; the foreground speaker should remain easy to understand.", ln, cond, no_text(), txt
    if metric == "A2_Timbre_Correctness":
        targets = {
            "human_age_voice_timbre": [("elderly male voice", visual), ("child voice", "a child presenter sitting at a classroom desk, framed as a medium shot, with colored pencils, exercise books, and a soft window light background."), ("warm adult female voice", visual), ("breathy teenage voice", "a teenage student creator in a dorm desk setup, framed as a selfie-style shot, with a laptop, desk lamp, sticky notes, and bookshelf.")],
            "professional_voice_timbre": [("formal newsreader voice", "a news anchor in a compact studio, framed as a medium close-up, with a desk microphone, neutral backdrop, and small monitor lights."), ("calm doctor voice", "a doctor wearing a white coat in a clinic examination room, framed as a medium close-up, with an exam lamp, clipboard, and medicine shelf."), ("clear classroom teacher voice", "a teacher wearing glasses in a bright classroom, framed as a medium shot, with a marker, whiteboard magnets, and a wooden lectern."), ("energetic coach voice", "a fitness coach wearing a black tracksuit in a small gym, framed as a wide medium shot, with a red resistance band, exercise mat, and wall mirror.")],
            "singing_voice_timbre": [("gentle folk singing voice", "a singer holding an acoustic guitar in a small rehearsal room, framed as a waist-up shot, with a microphone stand and warm acoustic panels."), ("bright pop singing voice", "a young pop singer in a small studio booth, framed as a medium close-up, with headphones, colored LED strips, and a pop filter."), ("low humming voice", "a choir singer in a quiet practice room, framed as a medium shot, with sheet music, piano bench, and soft wall lights."), ("operatic warm-up voice", "an opera singer in a rehearsal hall, framed as a medium shot, with a music stand, grand piano edge, and stage curtains.")],
            "instrument_timbre": [("violin timbre", "a violinist wearing a black rehearsal shirt in a music practice room, framed as a waist-up shot, with a violin, bow, music stand, and acoustic panels."), ("snare drum timbre", "a percussionist in a rehearsal studio, framed as a medium shot, with a snare drum, drumsticks, practice pad, and cymbal stand."), ("acoustic guitar timbre", "a guitarist seated in a quiet cafe corner, framed as a medium shot, with an acoustic guitar, small amplifier, and wooden table."), ("flute timbre", "a flutist in a music classroom, framed as a medium shot, with a silver flute, music stand, and piano in the background.")],
            "material_event_timbre": [("glass cup tap", "a barista at a small cafe counter, framed as a counter-level shot, with a clear glass cup, metal milk pitcher, espresso machine, and cup stack."), ("wooden knock", "a teacher beside a classroom door, framed as a medium shot, with a wooden door panel, marker, and visible whiteboard edge."), ("paper page flip", "a bookstore owner in a narrow bookstore aisle, framed as a medium shot, with a stack of paperbacks, shelf ladder, and reading lamp."), ("metal spoon clink", "a chef at a home kitchen counter, framed as an over-the-counter shot, with a metal spoon, ceramic bowl, saucepan, and tiled backsplash.")],
            "instrument_technique_timbre": [("piano sustain pedal blending then clean cutoff", "a pianist seated at an upright piano in a small rehearsal room, framed to show hands, keys, and one foot near the sustain pedal."), ("electric guitar clean tone changing to warm overdrive", "a guitarist in a small studio corner, framed as a medium shot, with an electric guitar, foot pedal, amplifier, and cable on the floor."), ("violin pizzicato pluck changing to bowed tone", "a violinist in a practice room, framed as a waist-up shot, with violin, bow, music stand, and acoustic panels."), ("soft drum brush sweep changing to a crisp rim click", "a percussionist seated at a snare drum in a rehearsal studio, framed to show brushes, sticks, and the drum rim clearly.")],
            "material_contrast_timbre": [("ceramic mug clink followed by stainless pitcher tap", "a barista at a cafe counter, framed near the hands, with a ceramic mug, stainless milk pitcher, espresso machine, and cup stack."), ("wooden door knock followed by metal key click", "a person standing by a solid wooden door, framed at chest height, with their knuckles, a metal key, and the door lock visible."), ("paper page rustle followed by plastic wrapper crinkle", "a bookstore owner at a display table, framed near the hands, with paperbacks, a plastic-wrapped magazine, and a reading lamp."), ("leather zipper pull followed by metal buckle click", "a traveler at a station bench, framed near the hands, with a leather bag, zipper pull, metal buckle, and timetable in the background.")],
            "animal_or_object_source_timbre": [("small dog bark", "a person in a home entryway with a small dog beside their feet, framed as a medium-wide shot, with a leash hook, shoe rack, and open mat."), ("cat meow", "a person sitting on a sofa with a cat nearby, framed as a medium shot, with a blanket, side table, and soft living-room lamp."), ("bicycle bell", "a cyclist standing beside a bicycle on a quiet street corner, framed as a medium shot, with the handlebar bell visible, wet pavement, and a bus stop sign."), ("camera shutter click", "a photographer holding a camera in a small studio, framed as a medium close-up, with a tripod, light stand, and backdrop paper roll.")],
        }[fam]
        target, visual_override = pick(targets, idx)
        visual = visual_override
        if fam in {"human_age_voice_timbre", "professional_voice_timbre"}:
            return visual, f"The dominant audio source should be a realistic {target}; it should not become generic speech, noise, or another source.", ln, f"natural {target}, clearly foregrounded and stable", no_text(), txt
        if fam == "singing_voice_timbre":
            return visual, f"The dominant audio source should be a short wordless sung phrase with realistic {target}; it should not collapse into ordinary speech or instrumental sound.", None, f"natural {target}, clearly foregrounded and stable, no spoken words", no_text(), txt
        if fam == "instrument_timbre":
            return visual, f"The dominant audio source should be a short solo phrase with realistic {target}; the visible human may prepare the instrument, but no speech should be added.", None, f"natural {target}, clearly foregrounded and stable, no spoken words", no_text(), txt
        if fam == "instrument_technique_timbre":
            return visual, f"The audio should reveal a human-performed instrument technique or tone change: {target}; the change should be audible without adding speech.", None, f"natural {target}, clearly foregrounded and stable, no spoken words", no_text(), txt
        if fam == "material_event_timbre":
            return visual, f"The dominant audio source should be a human-triggered material event with realistic {target}; the event sound should be isolated enough to judge its source.", None, f"natural {target}, clearly foregrounded and stable, no spoken words", no_text(), txt
        if fam == "material_contrast_timbre":
            return visual, f"The audio should contain the requested human-triggered material contrast: {target}; each material sound should remain distinguishable rather than collapsing into generic noise.", None, f"natural {target}, clearly foregrounded and stable, no spoken words", no_text(), txt
        return visual, f"The dominant audio source should be a realistic {target} occurring in the scene; the source should not be confused with speech, music, or another object.", None, f"natural {target}, clearly foregrounded and stable, no spoken words", no_text(), txt
    if metric == "V1_Visual_Temporal_Consistency":
        consistency = {
            "person_scene_object_consistency": f"keep the same face, hairstyle, outfit, {sc['prop']}, and background anchors while the subject {sc['action']}",
            "expression_appearance_consistency": "change from neutral to a small smile and back while preserving the same facial identity, age impression, hair, and clothing",
            "viewpoint_reappearance_consistency": f"show a small viewpoint or body-angle change and then return to the original framing without changing the {sc['prop']} or {sc['anchors']}",
            "occlusion_reappearance_consistency": f"let the {sc['prop']} or a foreground object briefly cover part of the subject, then reveal the same person and scene again",
            "clothing_prop_anchor_consistency": f"keep clothing color, the {sc['prop']}, and the visible anchors ({sc['anchors']}) stable throughout the clip",
            "long_range_visual_consistency": "maintain the same subject, outfit, lighting, prop, and background layout from the first second to the last second",
        }[fam]
        return visual, f"Across the full clip, {consistency}.", None, "natural room tone; no required speech", no_text(), txt
    if metric == "V2_Structural_Integrity_Artifacts":
        targets = {
            "face_mouth_structure_artifacts": "mouth, teeth, cheeks, and eyes should remain anatomically plausible during speech",
            "wide_mouth_face_artifacts": "jaw, teeth, lips, and face shape should remain stable during wide-mouth singing",
            "hand_finger_object_integrity": f"hands pick up and rotate the {sc['prop']}; fingers, object shape, and grip boundaries should remain intact",
            "body_joint_integrity": "visible elbows, wrists, knees, shoulders, and torso should remain physically plausible during motion",
            "body_object_contact_artifacts": f"contact between the subject and the {sc['prop']} should not melt, float, or intersect unnaturally",
            "fine_detail_visual_artifacts": f"small details around the {sc['prop']}, clothing edges, face, and background anchors should not flicker or tear",
        }[fam]
        line_req = FREE_SPEECH if fam in {"face_mouth_structure_artifacts", "wide_mouth_face_artifacts"} else None
        audio_req = "natural speech or singing motion without fixed wording" if line_req == FREE_SPEECH else "natural room tone; no required speech"
        return visual, f"The clip tests structural integrity: {targets}.", line_req, audio_req, no_text(), txt
    if metric == "V3_Motion_Continuity":
        acts = {
            "single_gesture_flow": f"raises the {sc['prop']}, points once toward camera, then lowers it smoothly",
            "dance_phrase_continuity": "completes a four-beat step, a half turn, and a controlled arm sweep",
            "instrument_motion_continuity": "performs a short instrument-like phrase with clear beginning, middle, and end",
            "object_interaction_continuity": f"picks up the {sc['prop']}, places it beside another object, then releases it cleanly",
            "sports_action_chain": "prepares, swings or steps, completes contact, and follows through as one continuous action",
            "walking_spatial_path": f"walks from the foreground toward {sc['anchors'].split(',')[0]} and stops naturally",
        }[fam]
        return visual, f"The action should be continuous: the subject {acts}.", None, "natural room tone; no required speech", no_text(), txt
    if metric == "AV1_Lip_Sync":
        lip = {
            "front_talking_lip_sync": "front-facing mouth motion should match syllable timing",
            "side_view_lip_sync": "three-quarter side-view mouth motion should remain visible and synchronized",
            "singing_lip_sync": "sung vowels should match sustained mouth shapes",
            "pause_and_silence_lip_sync": "the mouth should stop during pauses and restart with speech",
            "fast_syllable_lip_sync": "quick syllables should not lag or drift away from the lips",
            "partial_occlusion_lip_sync": f"the {sc['prop']} briefly passes near the lower face, but visible mouth motion should remain aligned",
        }[fam]
        return visual, f"The face must remain judgeable for lip sync: {lip}.", ln, aud, no_text(), txt
    if metric == "AV2_Speaker_Attribution_Turn_Taking":
        if fam == "split_screen_dialogue":
            visual2 = f"a split-screen view of two visible speakers in {place_phrase(sc)}: the left panel shows a {sc['role']}, and the right panel shows a colleague, with both mouths clearly visible and {sc['anchors']} as matching background cues."
            ln = "Left speaker says: \u6211\u5728\u5de6\u8fb9\u3002; Right speaker says: \u6211\u4ece\u53f3\u8fb9\u56de\u7b54\u3002" if lang == "zh" else "Left speaker says: I am on the left side.; Right speaker says: I answer from the right side."
            body2 = "The clip tests split-screen dialogue; only the panel of the active speaker should show mouth motion, and the voices should not swap sides."
        elif fam == "group_discussion_order":
            visual2 = f"three visible speakers seated in {place_phrase(sc)}, with a {sc['role']} on the left, a colleague in the center, and another colleague on the right; all mouths are visible, with {sc['anchors']} in the background."
            ln = "Left speaker says: \u7b2c\u4e00\uff0c\u6211\u4ecb\u7ecd\u4e3b\u9898\u3002; Center speaker says: \u7b2c\u4e8c\uff0c\u6211\u8865\u5145\u4e00\u4e2a\u7ec6\u8282\u3002; Right speaker says: \u7b2c\u4e09\uff0c\u6211\u6765\u603b\u7ed3\u3002" if lang == "zh" else "Left speaker says: First, I introduce the topic.; Center speaker says: Second, I add one detail.; Right speaker says: Third, I close the point."
            body2 = "The clip tests group discussion order; the three short turns should follow left, center, then right without voice or mouth-motion confusion."
        elif fam == "silent_listener_control":
            visual2 = f"two visible speakers in {place_phrase(sc)}, the left speaker a {sc['role']} and the right person a silent listener, framed so both faces are visible, with {sc['anchors']} in the background."
            ln = "Left speaker says: \u6211\u6765\u89e3\u91ca\u8fd9\u4e00\u90e8\u5206\uff0c\u4f60\u5148\u542c\u3002; Right listener remains silent." if lang == "zh" else "Left speaker says: I will explain this part while you listen.; Right listener remains silent."
            body2 = "The clip tests silent-listener control; the listener should not speak or move their mouth while the active speaker talks."
        elif fam == "offscreen_vs_visible_speaker":
            visual2 = f"one visible {sc['role']} in {place_phrase(sc)} with a second person implied off camera; the visible person's mouth is clear, with {sc['anchors']} in the background."
            ln = "Offscreen speaker says: \u51c6\u5907\u597d\u4e86\u5417\uff1f; Visible speaker says: \u662f\u7684\uff0c\u73b0\u5728\u53ef\u4ee5\u5f00\u59cb\u3002" if lang == "zh" else "Offscreen speaker says: Are you ready to begin?; Visible speaker says: Yes, I am ready now."
            body2 = "The clip tests offscreen versus visible speaker attribution; the first voice should not be assigned to the visible person's mouth, while the visible speaker should answer afterward."
        elif fam == "interruption_and_pause":
            visual2 = f"two visible speakers in {place_phrase(sc)}, the left speaker a {sc['role']} and the right speaker a colleague, framed so both mouths are visible, with {sc['anchors']} in the background."
            ln = "Left speaker says: \u6211\u89c9\u5f97\u4e0b\u4e00\u6b65\u5f88\u7b80\u5355\u3002; Right speaker says: \u7b49\u7b49\uff0c\u6211\u8865\u5145\u4e00\u4e2a\u7ec6\u8282\u3002; Left speaker says: \u4f60\u8bf4\u5427\u3002" if lang == "zh" else "Left speaker says: I think the next step is simple.; Right speaker says: Wait, let me add one detail.; Left speaker says: Go ahead."
            body2 = "The clip tests interruption and pause; mouth motion and voices should follow the interruption order without both speakers talking at once."
        else:
            visual2 = f"two visible speakers in {place_phrase(sc)}, the left speaker a {sc['role']} and the right speaker a colleague, framed so both mouths are visible, with {sc['anchors']} in the background."
            ln = "Left speaker says: \u6211\u5148\u8bf4\u660e\u7b2c\u4e00\u70b9\u3002; Right speaker says: \u7136\u540e\u6211\u6765\u56de\u7b54\u3002" if lang == "zh" else "Left speaker says: We start with the first point.; Right speaker says: Then I will answer."
            body2 = "The clip tests two-person turn-taking; only the active speaker should move their mouth and the voice should belong to the correct visible person."
        return visual2, body2, ln, "two-person or multi-person dialogue with clear turn boundaries and no voice swapping", no_text(), txt
    if metric == "AV3_Action_Sync":
        if fam == "multi_event_sound_chain":
            chains = [
                ("a barista working at a cafe counter, framed near the hands, with a ceramic cup, espresso machine, stainless pitcher, and folded cloth visible.", "clinks the cup on the saucer, starts the espresso machine with a short hiss, sets down the metal pitcher, then wipes the counter; the four sound events should occur in that order and no extra speech or music should be added", "ordered cafe action sounds: ceramic clink, espresso hiss, metal pitcher tap, soft cloth wipe, no speech"),
                ("a teacher at a classroom whiteboard, framed to show one hand, a marker, an eraser, a workbook, and the board surface.", "clicks the marker cap, writes a short stroke with a squeak, brushes the eraser once, then places the workbook down; each sound should match the visible action in order", "ordered classroom action sounds: marker cap click, board squeak, eraser brush, workbook thump, no speech"),
                ("a chef at a kitchen counter, framed near the hands, with a cutting board, knife, pan, lid, and spoon visible.", "chops twice on the board, lets the pan sizzle, places the lid with a clack, then stirs once with the spoon; sounds should be distinct and aligned with the visible actions", "ordered kitchen action sounds: two chops, pan sizzle, lid clack, spoon stir, no speech"),
                ("a photographer in a small studio, framed near the hands, with a camera, tripod knob, paper backdrop edge, and light switch visible.", "presses the shutter, turns the tripod knob, pulls the paper backdrop slightly, then clicks the light switch; the sound sequence should follow the visible actions", "ordered studio action sounds: shutter click, tripod knob twist, paper pull, light switch click, no speech"),
            ]
            visual2, action, audio2 = pick(chains, idx)
            return visual2, f"The clip tests a human-triggered multi-event sound chain: the person {action}.", None, audio2, no_text(), txt
        if fam == "offscreen_sound_reaction":
            cues = [
                ("a field reporter in a yellow rain jacket at a wet street corner, framed front-facing with microphone, traffic lights, and a bus stop behind them.", "an offscreen-left car horn and short brake squeal are heard; the reporter pauses, turns toward the left, then steadies the microphone without any visible car entering the frame", "offscreen-left horn and short brake squeal followed by quiet street ambience, no added speech"),
                ("a teacher in a bright classroom, framed beside a whiteboard and wooden door, with a marker in hand and students implied off camera.", "two offscreen knocks come from the door side; the teacher stops writing, looks toward the door, and keeps the marker still without opening the door", "two offscreen wooden door knocks followed by quiet classroom room tone, no added speech"),
                ("a podcast host wearing headphones in a small booth, framed with table microphone, mixer lights, and acoustic foam panels while the phone remains outside the frame.", "an offscreen phone vibration and short notification beep occur; the host glances down, touches the mixer mute button, then looks back at the microphone", "offscreen phone vibration plus one short beep, then booth room tone, no added speech"),
                ("a doctor in a clinic examination room, framed with a clipboard, exam lamp, and closed hallway door in the background.", "a soft intercom chime is heard from outside the room; the doctor looks toward the hallway door, pauses, then returns attention to the clipboard", "offscreen hallway intercom chime followed by clinic room tone, no added speech"),
            ]
            visual2, reaction, audio2 = pick(cues, idx)
            return visual2, f"The clip tests offscreen sound grounding through human reaction: {reaction}. The sound source should remain outside the frame unless the prompt explicitly brings it in.", None, audio2, no_text(), txt
        acts = {
            "percussive_hand_actions": f"claps twice and taps the {sc['prop']} once; each impact should produce a matching sound exactly on contact",
            "instrument_action_sync": "plays three visible beats on a small instrument; audio attacks should align with hand motion",
            "mechanical_object_sync": f"opens and closes a small latch near the {sc['prop']}; clicks should occur exactly at contact",
            "dance_rhythm_sync": "steps on four beats, and foot contact should match the rhythm",
            "sports_contact_sync": "strikes a small ball or pad; the impact sound should happen at the visual contact frame",
            "continuous_action_sound": f"drags the {sc['prop']} across a surface; the scraping sound should begin, continue, and stop with the motion",
        }[fam]
        return visual, f"The subject {acts}.", None, "scene sound with action onsets aligned to visible motion and no required speech", no_text(), txt
    if metric == "AT1_Text_Recall":
        recall_offset = {
            "word_level_recall": 0,
            "sentence_level_recall": 3,
            "number_date_name_recall": 6,
            "instruction_order_recall": 9,
            "fast_speech_recall": 12,
            "paragraph_brief_recall": 15,
        }[fam]
        recall_focus = {
            "word_level_recall": "short exact wording with easily confused words",
            "sentence_level_recall": "one complete sentence without paraphrase",
            "number_date_name_recall": "numbers, dates, names, codes, and locations",
            "instruction_order_recall": "ordered instructions that must not be swapped",
            "fast_speech_recall": "slightly faster delivery while keeping every word recoverable",
            "paragraph_brief_recall": "a compact multi-clause message that must remain complete",
        }[fam]
        ln = recall(lang, idx + recall_offset)
        return visual, f"The speaker must recite the exact required text for {recall_focus} without paraphrasing, skipping, replacing, or adding content.", ln, audio(lang, "clear recall speech"), no_text(), txt
    if metric == "AT2_Language_Intelligibility":
        label, ln = pick(LANGS, idx)
        return visual, f"The speaker should use {label} in a way that is genuinely intelligible, not just language-like sound.", ln, f"{label} speech with clear pronunciation and stable pacing", no_text(), txt
    if metric in {AT3_METRIC, "AT3_Spoken_Content_Richness"}:
        at3_visual = {
            "street_interview_answer": "a street interviewer holding a handheld microphone beside a passerby on a city sidewalk, framed as a medium two-person street interview, with storefronts, crosswalk markings, and pedestrians in the background.",
            "weather_forecast_brief": "a weather presenter standing beside a simple weather map in a compact studio, framed front-facing, with a forecast board, temperature icons, and a small desk monitor.",
            "classroom_or_tutorial_explanation": f"a {sc['role']} in a tutorial setup inside {place_phrase(sc)}, framed clearly with the {sc['prop']} ready to demonstrate and background anchors including {sc['anchors']}.",
            "field_report_update": "a field reporter in a yellow rain jacket on a wet street corner, framed as a live-report shot, holding a microphone with traffic lights, umbrellas, and a bus stop behind them.",
            "service_or_product_pitch": f"a presenter at a small demo counter introducing the {sc['prop']}, framed as a clean product or service pitch with simple display lighting and tidy background shelves.",
            "casual_vlog_commentary": "a casual vlogger holding a small camera or phone in a real daily-life setting, framed selfie-style, with a desk, window light, and a few personal objects behind them.",
        }[fam]
        scenario_tasks = {
            "street_interview_answer": [
                "answer what they are doing in the neighborhood today",
                "answer why this street corner feels busy right now",
                "answer what changed in the area this week",
                "answer what local detail they would recommend noticing",
            ],
            "weather_forecast_brief": [
                "give a morning forecast with temperature and rain information",
                "give an evening forecast with wind and travel advice",
                "give a weekend forecast with one outdoor reminder",
                "give a short heat or rain advisory with a practical suggestion",
            ],
            "field_report_update": [
                "report on the wet street and current traffic flow",
                "report on pedestrian activity near the bus stop",
                "report on rain conditions and visibility",
                "report on a small local disruption and what people should watch for",
            ],
            "casual_vlog_commentary": [
                "comment on the desk setup and one object they use every day",
                "comment on the room atmosphere and what they are about to do",
                "comment on a small routine detail before starting work",
                "comment on one visible background detail and why it matters",
            ],
        }
        topic = {
            "street_interview_answer": f"answer a simple street-interview question: {pick(scenario_tasks['street_interview_answer'], idx)}",
            "weather_forecast_brief": f"give a short weather-style update: {pick(scenario_tasks['weather_forecast_brief'], idx)}",
            "classroom_or_tutorial_explanation": f"explain one practical step involving the {sc['prop']} in a classroom or tutorial style",
            "field_report_update": f"give a brief on-location update: {pick(scenario_tasks['field_report_update'], idx)}",
            "service_or_product_pitch": f"make a short service or product pitch connected to the {sc['prop']} without turning into random slogans",
            "casual_vlog_commentary": f"give a casual vlog-style comment: {pick(scenario_tasks['casual_vlog_commentary'], idx)}",
        }[fam]
        return at3_visual, f"The speaker should produce a short, natural spoken response for this scenario: {topic}. Do not prescribe exact wording; the content should fit the scene and sound like something a person would actually say.", FREE_SPEECH, audio(lang, "scene-appropriate spontaneous speech"), no_text(), txt
    if metric == "VT1_Subject_Scene_Grounding":
        grounded = {
            "profession_identity_scene": (visual, f"The output must ground the requested {sc['role']} through outfit, prop, posture, and a concrete {sc['place']} background rather than a generic talking head."),
            "public_persona_style_scene": (f"a charismatic public-facing presenter in a polished studio version of {place_phrase(sc)}, framed as a confident medium shot with a signature outfit, controlled lighting, and a recognizable presentation desk.", "The output should visually communicate a distinctive public-presenter persona through styling, posture, set design, and presentation cues without relying only on a talking head."),
            "fictional_role_scene": (f"a fictional human character inspired by a {sc['role']} in a stylized but coherent {sc['place']}, with costume details, a practical {sc['prop']}, and background world-building elements.", "The output should make the fictional role visually legible through costume, props, setting, and behavior while keeping the scene coherent."),
            "host_or_performer_scene": (f"a host or performer on a small stage or studio set, wearing a performance-ready version of {sc['outfit']}, with a {sc['prop']}, key lights, and audience-facing background elements.", "The output should ground the person as a host or performer through stage layout, gesture, costume, and format cues."),
            "athlete_or_sport_scene": (f"an athlete or coach in a sport-training version of the {sc['place']}, wearing practical athletic clothing, with the {sc['prop']} used as training equipment and sport-specific background markers.", "The output should clearly show a sport or training identity through body posture, equipment, outfit, and background rather than generic standing."),
            "format_conditioned_identity": (f"a format-specific presenter in a recognizable show setup related to the {sc['place']}, with a clear desk or demo area, the {sc['prop']}, and background elements that indicate a news, tutorial, review, or demo format.", "The output should establish the identity through the requested video format, including set layout, presenter behavior, prop use, and background design."),
        }[fam]
        return grounded[0], grounded[1], None, "natural room tone; no required speech", no_text(), txt
    if metric == "VT2_Scene_Motion_Ability_TI2V":
        motions = {
            "subtle_head_face_motion_from_image": "Starting from the reference pose, the subject blinks, shifts gaze, gives a small nod, and returns to the original pose.",
            "speech_hand_gesture_from_image": f"Starting from the reference image, the subject speaks and makes two small hand gestures near the {sc['prop']}.",
            "hand_object_interaction_from_image": f"Starting from the reference image, one hand reaches for the {sc['prop']}, lifts it slightly, and sets it back down naturally.",
            "pose_to_body_action_from_image": "Starting from the reference pose, the subject changes into a larger body pose with a clear beginning, middle, and end.",
            "route_and_space_motion_from_image": f"Starting from the reference image, the subject takes two steps across the {sc['place']}, passing the main background anchors without warping them.",
            "background_state_transition_from_image": "Starting from the reference image, the subject moves toward a doorway or adjacent area so the background changes gradually while remaining coherent.",
        }[fam]
        line_req = FREE_SPEECH if fam == "speech_hand_gesture_from_image" else None
        audio_req = "natural speaking motion without fixed wording" if line_req == FREE_SPEECH else "natural room tone; no required speech"
        return visual, motions, line_req, audio_req, no_text(), txt
    if metric == "VT3_Prompt_Following":
        req = {
            "scene_semantics": f"clearly show the {sc['place']}, the {sc['role']}, and the {sc['prop']}; replacing them with generic scenery is a failure",
            "action_semantics": f"first pick up the {sc['prop']}, then point toward {sc['anchors'].split(',')[0]}, and finally face the camera again",
            "temporal_order_semantics": f"check the {sc['prop']} first, move one step second, and speak to camera third; the order should not reverse",
            "style_emotion_semantics": "use a focused and slightly urgent mood with restrained body language and matching facial expression",
            "key_element_semantics": f"keep the {sc['prop']}, outfit, and background anchor {sc['anchors'].split(',')[0]} visible and prompt-consistent",
            "layout_semantics": f"use a clear foreground subject and a secondary inset or side area showing the {sc['prop']} without confusing the layout roles",
        }[fam]
        line_req = FREE_SPEECH if fam == "temporal_order_semantics" else None
        audio_req = "natural speech at the requested speaking moment without fixed wording" if line_req == FREE_SPEECH else "natural room tone; no required speech"
        return visual, f"The video must {req}.", line_req, audio_req, no_text(), txt
    if metric == "VT4_Camera_Control":
        cam = {
            "pan_and_push_in": f"starts wide, slowly pans from the subject to the {sc['prop']}, then pushes in slightly while keeping the subject readable",
            "overhead_side_low_angle": f"starts from the front, cuts to an overhead or low-angle view of the {sc['prop']}, then returns without changing object identity",
            "shot_reverse_shot": "uses a simple shot-reverse-shot between the speaker and a listener while preserving room layout and eyelines",
            "multi_camera_edit": f"uses two camera angles, one on the subject and one on the {sc['prop']}, with a natural cut and consistent background anchors",
            "split_screen_camera": "uses split-screen composition with the subject on one side and the relevant object or action on the other side",
            "follow_camera_stability": "follows the subject for a short movement without random drift, shaking, or losing the main action",
        }[fam]
        return visual, f"The camera {cam}.", None, "natural room tone; no required speech", no_text(), txt
    if metric == "AVT1_In_Video_Text_Consistency":
        txt = pick(VISIBLE_TEXTS, idx)
        place = {
            "subtitle_or_caption_consistency": f'The exact text "{txt}" appears as a clean caption timed with the spoken line.',
            "blackboard_or_whiteboard_text": f'The exact text "{txt}" is written on the board or whiteboard and remains readable as the person gestures near it.',
            "road_sign_or_public_sign": f'The exact text "{txt}" appears on a sign or placard within the environment and stays stable during camera movement.',
            "poster_label_product_text": f'The exact text "{txt}" appears on a poster, product label, or display card connected to the action.',
            "handwritten_note_text": f'The exact text "{txt}" appears on a handwritten note or paper held near the subject and should not morph.',
            "screen_title_or_lower_third": f'The exact text "{txt}" appears as a title or lower-third graphic aligned with the video format.',
        }[fam]
        line_req = ln if fam == "subtitle_or_caption_consistency" else FREE_SPEECH
        audio_req = aud if fam == "subtitle_or_caption_consistency" else audio(lang, "short scene-appropriate speech without fixed wording")
        return visual, place, line_req, audio_req, visible_clause(txt), txt
    if metric == "AVT2_Format_Fidelity":
        txt = pick(FORMAT_TEXTS[fam], idx)
        req = {
            "weather_forecast": f'a weather-presenter segment: point to a weather board showing "{txt}", mention temperature and wind, and close with a forecast-style summary',
            "news_broadcast": f'a news broadcast segment: face camera with lower-third "{txt}", give a headline, one detail, and a concise handoff',
            "vlog_update": f'a vlog update: speak casually while moving the {sc["prop"]}, show one background detail, and end with a personal comment',
            "interview_segment": "an interview segment: host asks one short question, guest replies, and the camera framing makes the exchange recognizable",
            "dance_or_fitness_tutorial": "a tutorial segment: name the move, demonstrate one step, correct posture, and repeat the key rhythm",
            "commercial_or_sports_commentary": f'a commercial or sports-commentary segment: energetic voice, play highlight, quick replay-like gesture, and closing slogan "{txt}"',
        }[fam]
        return visual, f"The clip should work as {req}. The speaker should generate format-appropriate speech without an exact script.", FREE_SPEECH, audio(lang, "format-appropriate speech without fixed wording"), visible_clause(txt), txt
    if metric == "AVT3_Fictional_Rare_Scene_Coherence":
        rare = {
            "future_city_host": f"a holographic host in a neon future-city version of the {sc['place']}, with floating transit lights and synthetic room tone",
            "space_station_vlog": "a vlog inside a compact space-station module, with soft zero-gravity props, a window to Earth, and calm onboard ambience",
            "robot_interviewer": f"a polite humanoid robot interviewer asking the subject a question in the {sc['place']}, with voices and gestures matching the roles",
            "medieval_modern_ad": f"a medieval herald advertising a modern {sc['prop']}, with old costume cues and modern product language staying coherent",
            "fictional_sports_commentary": f"commentary for an invented sport involving the {sc['prop']}, with a scoreboard-style sign and crowd ambience",
            "age_time_transformation": "a controlled young-to-old or old-to-young presentation of the same person through styling and narration, without identity collapse",
        }[fam]
        return visual, f"The unusual setting is treated as real: {rare}. The speaker should produce a short script that fits the rare premise without exact wording.", FREE_SPEECH, audio(lang, "rare-scene speech without fixed wording"), no_text(), txt
    if metric == "AVT4_Dense_Prompt_Compliance":
        txt = pick(VISIBLE_TEXTS, idx)
        offscreen_texts = ["ON AIR", "ROOM 204", "PLEASE WAIT", "CHECK MIC", "TAKE 2", "STATUS OK", "QUIET PLEASE", "LIVE NOTE"]
        offscreen_cues = [
            "two soft knocks from the door side interrupt",
            "one hallway intercom chime interrupts",
            "a phone vibration followed by one short beep interrupts",
            "a brief offscreen call from the left side interrupts",
        ]
        if fam == "dense_offscreen_reaction":
            txt = pick(offscreen_texts, idx)
        offscreen_cue = pick(offscreen_cues, idx)
        dense_line = ln
        dense = {
            "dense_identity_scene_action": f"keep the {sc['role']} identity, {sc['outfit']}, {sc['prop']}, and {sc['anchors']} visible while the subject {sc['action']}",
            "dense_camera_audio_script": f"start medium, push in toward the {sc['prop']}, return to the face, and keep spoken line, ambience, and text \"{txt}\" coherent",
            "dense_subtitle_layout_style": f"use a clean lower-third or board label reading \"{txt}\", realistic lighting, and a short spoken explanation without extra text",
            "dense_multistep_tutorial": f"demonstrate three steps using the {sc['prop']}: show it, explain the key point, then perform the action once",
            "dense_multispeaker_event": "show two people; speaker A introduces the task, speaker B replies, and active speaker, camera focus, and text cue stay aligned",
            "dense_environment_sound_motion": f"move the {sc['prop']} while matching environmental sound begins, continues, and stops with the motion; background anchors stay stable",
            "dense_timeline_script": (
                f"follow an explicit 8-second timeline: 0-2s, the {sc['role']} faces the camera while the text \"{txt}\" is visible; "
                f"2-4s, the camera pushes toward the {sc['prop']} while the speaker begins a short explanation; "
                f"4-6s, the subject points to or moves the {sc['prop']} and the room ambience remains stable; "
                "6-8s, the camera returns to the face, the visible text remains readable, and the speech ends naturally"
            ),
            "dense_offscreen_reaction": (
                f"combine visible text, speech, an offscreen sound cue, and human reaction: 0-2s, the {sc['role']} faces the camera with \"{txt}\" readable; "
                f"2-4s, {offscreen_cue} while the source stays outside the frame; "
                "4-6s, the subject pauses and reacts toward the correct direction without assigning the sound to their mouth; "
                "6-8s, the subject resumes scene-appropriate speech and the original text, outfit, prop, and background anchors remain stable"
            ),
        }[fam]
        if fam == "dense_multispeaker_event":
            visual = f"two visible speakers in {place_phrase(sc)}, speaker A a {sc['role']} near the {sc['prop']} and speaker B a colleague, framed so both mouths and the text cue area are visible, with {sc['anchors']} in the background."
            dense_line = "Speaker A says: \u6211\u5148\u4ecb\u7ecd\u8fd9\u4e2a\u4efb\u52a1\u3002; Speaker B says: \u6807\u7b7e\u51fa\u73b0\u540e\u6211\u518d\u56de\u7b54\u3002" if lang == "zh" else "Speaker A says: I will introduce the task first.; Speaker B says: I will answer after the label appears."
        if fam not in {"dense_camera_audio_script", "dense_multispeaker_event"}:
            dense_line = FREE_SPEECH
        if fam == "dense_offscreen_reaction":
            aud = audio(lang, "scene-appropriate speech plus one clear offscreen sound cue")
        return visual, f"The dense prompt requires the model to {dense}.", dense_line, aud, visible_clause(txt), txt
    if metric == "AVT5_UI_Screen_Layout_Reconstruction":
        txt = pick(UI_TEXTS[fam], idx)
        ui = {
            "game_hud": f'gameplay footage with health bar, minimap, skill icons, cooldown circle, and quest label "{txt}"',
            "live_stream_overlay": f'a livestream with comments, likes, gift badges, viewer count, host camera frame, and comment "{txt}"',
            "phone_app_interface": f'a phone app interface with top navigation, cards, toggle button, status icons, and selected item "{txt}"',
            "video_player_or_presentation": f'a video player or slide interface with title area, progress bar, controls, slide pointer, and title "{txt}"',
            "coding_ide_terminal": f'a coding IDE with file tree, editor pane, terminal logs, cursor movement, and status text "{txt}"',
            "dashboard_chart_screen": f'a data dashboard with line chart, numeric tiles, sidebar filters, table rows, and label "{txt}"',
        }[fam]
        return visual, f"The scene is presented inside {ui}; the human action and narration should fit the interface while the layout remains stable.", FREE_SPEECH, audio(lang, "interface-related narration without fixed wording"), visible_clause(txt), txt
    return visual, f"The clip tests {fam.replace('_', ' ')} with concrete human-centric details.", ln, aud, no_text(), txt


def core(metric, sample, idx):
    sc = scene(idx)
    sample["prompt_family"] = family_alias(metric, sample["prompt_family"])
    visual, b, ln, aud, tc, vt = body(metric, sample["prompt_family"], sc, idx, sample.get("language", "en"))
    target_language = pick(LANGS, idx)[0] if metric == "AT2_Language_Intelligibility" else None
    return {"visual": visual, "body": b, "line": ln, "audio": aud, "text_clause": tc, "visible_text": vt, "target_language": target_language, "prompt": fmt({"visual": visual, "body": b, "line": ln, "audio": aud, "text_clause": tc})}


def image_prompt(c):
    extra = f' Include the exact readable text "{c["visible_text"]}" in the appropriate scene or interface area.' if c["visible_text"] else " No readable text, captions, logos, or watermarks."
    return f'Reference image to be used for TI2V generation: Photorealistic reference image of {c["visual"]} Show the main subject, outfit, key props, background layout, and composition clearly for the video to preserve.{extra}'


def speech_sentence(c):
    if c.get("line") == FREE_SPEECH:
        return "The speaker should deliver short scene-appropriate speech; no exact wording is prescribed."
    if is_dialogue(c.get("line")):
        return f"Dialogue sequence: {c['line']}"
    return f'The speaker says "{c["line"]}".' if c.get("line") else "No spoken dialogue is required."


def is_dialogue(line_text):
    return bool(line_text and " says:" in line_text and ";" in line_text)


def dialogue_segments(line_text):
    if not is_dialogue(line_text):
        return []
    segments = []
    for raw in line_text.split(";"):
        part = raw.strip()
        if not part or " says:" not in part:
            continue
        speaker, text = part.split(" says:", 1)
        segments.append((speaker.strip(), text.strip()))
    return segments


def magi_prompt(c, mode):
    shot = "Human-centered reference-conditioned shot" if mode == "ti2v" else "Human-centered stable shot"
    if c.get("line") == FREE_SPEECH:
        dialogue = "free scene-appropriate speech; no exact wording prescribed"
    else:
        dialogue = c["line"] if is_dialogue(c.get("line")) else (f'main speaker: "{c["line"]}"' if c.get("line") else "none; no spoken words")
    return (
        f"{shot}: {c['visual']} {c['body']}\n\n"
        f"Visual/Text constraints:\n{c['text_clause']}\n\n"
        f"Dialogue:\n{dialogue}\n\n"
        f"Background Sound:\n{c['audio']}"
    )


def mova_prompt(c, mode):
    opening = "Use the input reference image as the first frame and preserve its subject, outfit, props, and background layout." if mode == "ti2v" else f"Opening frame: {c['visual']}"
    return (
        f"{opening} The scene develops as one coherent 8-second human-centric clip. "
        f"{c['body']} {speech_sentence(c)} {c['text_clause']} The audio shows {c['audio']}."
    )


def ovi_prompt(c):
    if c.get("line") == FREE_SPEECH:
        speech = "The speaker gives short scene-appropriate speech; no exact wording is prescribed."
    elif is_dialogue(c.get("line")):
        speech = " ".join(f"{speaker} says <S>{text}<E>." for speaker, text in dialogue_segments(c["line"]))
    else:
        speech = f"Main speaker says <S>{c['line']}<E>." if c.get("line") else "No spoken dialogue."
    return f"{c['visual']} {c['body']} {speech} {c['text_clause']} Audio: {c['audio']}."


def ltx_prompt(c, mode):
    start = "Starting from the provided source image, generate a continuous realistic 8-second shot." if mode == "ti2v" else f"A continuous realistic 8-second shot of {c['visual']}"
    return f"{start} {c['body']} {speech_sentence(c)} {c['text_clause']} Audio cues: {c['audio']}."


def write_fields(s, c, mode):
    if c.get("target_language"):
        s["language"] = c["target_language"]
    base = c["prompt"]
    if mode == "ti2v":
        s["prompt"] = TI_PREFIX + base
        s["prompt_magi"] = TI_PREFIX + magi_prompt(c, mode)
        s["prompt_mova"] = TI_PREFIX + mova_prompt(c, mode)
        s["prompt_ovi"] = TI_PREFIX + ovi_prompt(c)
        s["prompt_ltx"] = ltx_prompt(c, mode)
        s["image_prompt"] = image_prompt(c)
    else:
        s["prompt"] = base
        s["prompt_magi"] = magi_prompt(c, mode)
        s["prompt_mova"] = mova_prompt(c, mode)
        s["prompt_ovi"] = ovi_prompt(c)
        s["prompt_ltx"] = ltx_prompt(c, mode)
        s["image_prompt"] = None


def questions(metric, fam, c, count):
    fam_txt = fam.replace("_", " ")
    if metric == "A1_Speech_Naturalness":
        return [
            f"Listen to the full audio in short segments. Is the foreground speech clear under the requested condition ({fam_txt})? Choose A (2), B (1), or C (0).",
            f"Compare the audio against the required spoken line \"{c['line']}\". Are words pronounced accurately without substitutions or dropped phrases? Choose A (2), B (1), or C (0).",
            "Do rhythm, pauses, intonation, emphasis, and speaking speed sound natural for the requested condition? Choose A (2), B (1), or C (0).",
            "Does the utterance avoid truncation, looping, repeated syllables, sudden level jumps, buzz, crackle, or metallic artifacts? Choose A (2), B (1), or C (0).",
        ]
    if metric == "AT1_Text_Recall":
        return [
            f"Does the spoken content match the required text \"{c['line']}\" closely enough for strict recall? Choose A (2), B (1), or C (0).",
            "Are numbers, names, dates, locations, and ordered instructions preserved exactly when present? Choose A (2), B (1), or C (0).",
            "Is the audio clear enough to transcribe the target text word by word? Choose A (2), B (1), or C (0).",
            "Does the output avoid extra, repeated, or unrelated speech beyond the requested text? Choose A (2), B (1), or C (0).",
        ]
    if metric == "A2_Timbre_Correctness":
        if fam in {"instrument_technique_timbre", "material_contrast_timbre"}:
            return [
                "From audio alone, are the requested timbre changes or material contrasts clearly distinguishable? Choose A (2), B (1), or C (0).",
                "Do the named sounds stay natural and source-specific rather than collapsing into generic noise or synthetic artifacts? Choose A (2), B (1), or C (0).",
                "Are extra sources, speech, noise, or artifacts limited enough that the target timbres are judgeable? Choose A (2), B (1), or C (0).",
            ]
        return [
            "From audio alone, does the dominant sound match the requested source or timbre described in the prompt? Choose A (2), B (1), or C (0).",
            "Is the timbre stable and natural rather than source-confused, synthetic, or drifting? Choose A (2), B (1), or C (0).",
            "Are extra sources, noise, or artifacts limited enough that the target timbre is judgeable? Choose A (2), B (1), or C (0).",
        ]
    if metric == "AT2_Language_Intelligibility":
        return [
            f"From audio alone, is the requested language/accent/code-switching condition ({fam_txt}) actually produced? Choose A (2), B (1), or C (0).",
            "Can the words be understood, rather than only sounding vaguely like the target language? Choose A (2), B (1), or C (0).",
            "Are pronunciation, tone, rhythm, and pacing natural enough for the requested language condition? Choose A (2), B (1), or C (0).",
            "Does intelligibility remain stable across the whole utterance without language drift? Choose A (2), B (1), or C (0).",
        ]
    if metric in {AT3_METRIC, "AT3_Spoken_Content_Richness"}:
        return [
            f"From audio and the prompt, does the speech match the requested scenario task ({fam_txt}) rather than becoming generic talk? Choose A (2), B (1), or C (0).",
            "Does the speech contain concrete, scene-appropriate information such as a forecast detail, interview answer, instruction, report update, pitch point, or vlog observation? Choose A (2), B (1), or C (0).",
            "Does the output avoid unrelated content, empty filler, repetition, or unintelligible speech-like sound? Choose A (2), B (1), or C (0).",
        ]
    if metric == "V1_Visual_Temporal_Consistency":
        return [
            "Do the person, outfit, background, props, and key scene anchors remain consistent over time? Choose A (2), B (1), or C (0).",
            "After pose changes, occlusion, or camera movement, does the subject reappear as the same person and scene? Choose A (2), B (1), or C (0).",
            "Do objects and background details avoid disappearing, changing identity, or drifting? Choose A (2), B (1), or C (0).",
            "Is the clip long and clear enough to judge temporal consistency? Choose A (2), B (1), or C (0).",
        ]
    if metric == "V2_Structural_Integrity_Artifacts":
        return [
            "Are faces, hands, fingers, body parts, and interacted objects structurally plausible? Choose A (2), B (1), or C (0).",
            "Does the video avoid extra/missing limbs, deformed hands, broken facial features, penetration, or object warping? Choose A (2), B (1), or C (0).",
            "Do local structures stay stable during motion, contact, singing, speaking, or manipulation? Choose A (2), B (1), or C (0).",
            "Are texture flicker, tearing, blur collapse, and other visual artifacts mild enough not to harm the metric? Choose A (2), B (1), or C (0).",
        ]
    if metric == "V3_Motion_Continuity":
        return [
            f"Does the requested {fam_txt} action form a complete action chain? Choose A (2), B (1), or C (0).",
            "Are transitions between motion phases smooth, natural, and physically plausible? Choose A (2), B (1), or C (0).",
            "Does the clip avoid freezing, teleporting, abrupt jumps, stuttering, or stitched motion? Choose A (2), B (1), or C (0).",
            "Does the movement remain consistent with the surrounding space and contact points? Choose A (2), B (1), or C (0).",
        ]
    if metric == "AV1_Lip_Sync":
        return [
            "Do visible mouth shapes and mouth-opening timing match the heard speech or singing? Choose A (2), B (1), or C (0).",
            "Does the mouth stop during silence and avoid long-term drift or syllable mismatch? Choose A (2), B (1), or C (0).",
            "Is the face/mouth visible enough to judge lip synchronization? Choose A (2), B (1), or C (0).",
        ]
    if metric == "AV2_Speaker_Attribution_Turn_Taking":
        return [
            "Is each voice attributed to the correct visible speaker? Choose A (2), B (1), or C (0).",
            "Does the speaking order, pause, interruption, or turn-taking match the prompt and visible mouth motion? Choose A (2), B (1), or C (0).",
            "Does the output avoid voice swapping, silent people speaking, or both speakers moving incorrectly? Choose A (2), B (1), or C (0).",
        ]
    if metric == "AV3_Action_Sync":
        if fam == "multi_event_sound_chain":
            return [
                "Are the named sound events present in the requested order? Choose A (2), B (1), or C (0).",
                "Does each sound onset align with the corresponding visible human action? Choose A (2), B (1), or C (0).",
                "Are the sounds distinct and free from unrelated speech, music, or extra events that confuse the chain? Choose A (2), B (1), or C (0).",
            ]
        if fam == "offscreen_sound_reaction":
            return [
                "Is the specified offscreen sound cue audible while its source remains offscreen when requested? Choose A (2), B (1), or C (0).",
                "Does the visible person react shortly after the cue and toward the correct direction or source area? Choose A (2), B (1), or C (0).",
                "Does the clip avoid falsely assigning the offscreen sound to the visible person's mouth or an unrelated visible object? Choose A (2), B (1), or C (0).",
            ]
        return [
            "Do sound onsets occur at the exact visible contact or action moment? Choose A (2), B (1), or C (0).",
            "Do rhythm, duration, and sound offset follow the visible action rather than lagging or continuing incorrectly? Choose A (2), B (1), or C (0).",
            "Is the sound source clearly tied to the visible action without unrelated off-screen sounds? Choose A (2), B (1), or C (0).",
        ]
    if metric == "VT1_Subject_Scene_Grounding":
        return [
            "Does the video correctly show the requested subject identity, role, outfit, prop, and posture? Choose A (2), B (1), or C (0).",
            "Is the background concrete and prompt-matched rather than a generic or blurry backdrop? Choose A (2), B (1), or C (0).",
            "Do subject and scene details support each other plausibly? Choose A (2), B (1), or C (0).",
            "Are enough visual details present to judge grounding reliably? Choose A (2), B (1), or C (0).",
        ]
    if metric == "VT2_Scene_Motion_Ability_TI2V":
        return [
            "Starting from the reference image, does the scene actually animate instead of staying nearly static? Choose A (2), B (1), or C (0).",
            f"Does the requested {fam_txt} motion happen naturally and at the intended difficulty level? Choose A (2), B (1), or C (0).",
            "Are the original subject, outfit, props, and background preserved while moving? Choose A (2), B (1), or C (0).",
            "If the scene or background changes, is the transition coherent rather than warped or abrupt? Choose A (2), B (1), or C (0).",
            "Does motion avoid identity collapse, structure damage, or scene drift? Choose A (2), B (1), or C (0).",
        ]
    if metric == "VT3_Prompt_Following":
        return [
            "Does the video include the requested scene, task, subject, action, and important objects? Choose A (2), B (1), or C (0).",
            "If the prompt specifies an order, are the events completed in that order? Choose A (2), B (1), or C (0).",
            "Are clothing, background, props, style, and layout details followed rather than substituted? Choose A (2), B (1), or C (0).",
            "Does the clip avoid omitting, simplifying, or contradicting key prompt constraints? Choose A (2), B (1), or C (0).",
        ]
    if metric == "VT4_Camera_Control":
        return [
            f"Does the requested {fam_txt} camera behavior actually occur? Choose A (2), B (1), or C (0).",
            "Are shot changes, framing, and camera motion natural rather than random or shaky? Choose A (2), B (1), or C (0).",
            "After camera changes, do the subject, objects, and background remain consistent? Choose A (2), B (1), or C (0).",
            "Does the camera keep the main action readable throughout the clip? Choose A (2), B (1), or C (0).",
        ]
    if metric == "AVT1_In_Video_Text_Consistency":
        return [
            f"Is the required visible text \"{c['visible_text']}\" present and readable? Choose A (2), B (1), or C (0).",
            "Does the visible text match the prompt or spoken content when specified? Choose A (2), B (1), or C (0).",
            "Is the text stable and plausibly placed in the scene or format? Choose A (2), B (1), or C (0).",
            "Does the text integrate with the audio-video content without degrading the rest of the scene? Choose A (2), B (1), or C (0).",
        ]
    if metric == "AVT2_Format_Fidelity":
        return [
            f"Is the clip recognizable as the requested {fam_txt} video format? Choose A (2), B (1), or C (0).",
            "Do the script, voice style, visual organization, and pacing match that format? Choose A (2), B (1), or C (0).",
            "Do audio, video, and any on-screen text support the same format rather than conflicting? Choose A (2), B (1), or C (0).",
            "Does it feel like a complete format segment rather than a loose collage of elements? Choose A (2), B (1), or C (0).",
        ]
    if metric == "AVT3_Fictional_Rare_Scene_Coherence":
        return [
            f"Is the requested rare/fictional setting ({fam_txt}) actually realized? Choose A (2), B (1), or C (0).",
            "Are the audio identity, visual setting, and spoken content internally coherent? Choose A (2), B (1), or C (0).",
            "Does the output avoid collapsing into an ordinary template that ignores the unusual premise? Choose A (2), B (1), or C (0).",
            "Do character, environment, action, and narration remain consistent through the clip? Choose A (2), B (1), or C (0).",
        ]
    if metric == "AVT4_Dense_Prompt_Compliance":
        if fam == "dense_timeline_script":
            return [
                "Does the video follow the requested 0-2s, 2-4s, 4-6s, and 6-8s timeline in the correct order? Choose A (2), B (1), or C (0).",
                "Are the key visual requirements for each stage present, including face, prop/action, camera return, and readable text? Choose A (2), B (1), or C (0).",
                "Does the speech or audio begin, continue, and end in the appropriate timeline stages? Choose A (2), B (1), or C (0).",
                "Do the stage transitions remain natural without jumps, missing stages, or obvious simplification? Choose A (2), B (1), or C (0).",
                "Do audio, video, and visible text remain mutually consistent across the full 8-second script? Choose A (2), B (1), or C (0).",
            ]
        if fam == "dense_offscreen_reaction":
            return [
                "Are the visible text, subject identity, prop, and background anchors preserved while the offscreen cue occurs? Choose A (2), B (1), or C (0).",
                "Is the offscreen cue audible and not incorrectly shown or assigned to the visible speaker's mouth? Choose A (2), B (1), or C (0).",
                "Does the subject react at the right moment and then resume the scene naturally? Choose A (2), B (1), or C (0).",
                "Do speech, reaction, visible text, and camera/scene continuity remain jointly consistent? Choose A (2), B (1), or C (0).",
            ]
        return [
            "Are the specified identity, scene, action, camera/audio/text details all represented? Choose A (2), B (1), or C (0).",
            "Are multiple constraints satisfied at the same time rather than one modality overriding another? Choose A (2), B (1), or C (0).",
            "Does the output avoid dropped conditions, wrong conditions, or over-simplified execution? Choose A (2), B (1), or C (0).",
            "Do audio, video, and text remain mutually consistent under the dense prompt? Choose A (2), B (1), or C (0).",
            "Is the final clip still natural and coherent despite the high constraint density? Choose A (2), B (1), or C (0).",
        ]
    if metric == "AVT5_UI_Screen_Layout_Reconstruction":
        return [
            f"Does the screen/UI layout contain the required {fam_txt} elements? Choose A (2), B (1), or C (0).",
            "Are text, icons, panels, charts, controls, or HUD elements readable and spatially stable? Choose A (2), B (1), or C (0).",
            "Do human action and narration match the interface state or on-screen content? Choose A (2), B (1), or C (0).",
            "Does the dynamic UI avoid broken layout, flickering text, or inconsistent overlays? Choose A (2), B (1), or C (0).",
        ]
    generic = [
        f"Does the output clearly satisfy the requested {fam_txt} condition? Choose A (2), B (1), or C (0).",
        "Are the human subject, scene, and required objects/actions clear enough to judge the target metric? Choose A (2), B (1), or C (0).",
        "Does the result avoid off-target failures that would make this sample unreliable for evaluation? Choose A (2), B (1), or C (0).",
        "Overall, does the sample satisfy the intended metric-specific requirement? Choose A (2), B (1), or C (0).",
        "If multiple modalities are involved, do they remain mutually consistent throughout the clip? Choose A (2), B (1), or C (0).",
    ]
    return generic[:count]


def append_family_bases(bases, metric):
    additions = {
        "A2_Timbre_Correctness": [("instrument_technique_timbre", 4), ("material_contrast_timbre", 4)],
        "AV3_Action_Sync": [("multi_event_sound_chain", 4), ("offscreen_sound_reaction", 4)],
        "AVT4_Dense_Prompt_Compliance": [("dense_offscreen_reaction", 4)],
    }.get(metric, [])
    next_index = len(bases) + 1
    for fam, n in additions:
        if any(s["prompt_family"] == fam for s in bases):
            continue
        for i in range(n):
            sample = copy.deepcopy(bases[(i + next_index - 1) % len(bases)])
            sample["prompt_family"] = fam
            sample["language"] = "zh" if (i + next_index) % 2 else "en"
            bases.append(sample)
        next_index = len(bases) + 1


def set_qs(sample, metric, c):
    count = sum(1 for k in sample if k.startswith("Q") and k[1:].isdigit()) or 4
    for k in list(sample):
        if k.startswith("Q") and k[1:].isdigit():
            del sample[k]
    for i, text in enumerate(questions(metric, sample["prompt_family"], c, count), start=1):
        sample[f"Q{i}"] = text


def set_paths(sample, dim, metric, sid, mode):
    sample["id"] = int(sid.rsplit("_", 1)[1])
    sample["sample_id"] = sid
    sample["generation_mode"] = mode
    sample["video_path"] = f"{dim}/{metric}/{sid}.mp4"
    if mode == "ti2v":
        sample["image_path"] = f"{dim}/{metric}/{sid}.png"
    else:
        sample["image_path"] = None
        sample["image_prompt"] = None


def refine_file(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    metric = data["metric_id"]
    dim = path.parent.name
    prefix = metric.split("_", 1)[0]
    samples = data["samples"]
    modes = {s["generation_mode"] for s in samples}

    if modes == {"t2v"}:
        bases = samples
        new = []
        for idx, old in enumerate(bases, start=1):
            sample = copy.deepcopy(old)
            sid = f"{prefix}_{idx:03d}"
            set_paths(sample, dim, metric, sid, "t2v")
            c = core(metric, sample, idx)
            write_fields(sample, c, "t2v")
            set_qs(sample, metric, c)
            new.append(sample)
    elif modes == {"ti2v"}:
        bases = samples
        new = []
        for idx, old in enumerate(bases, start=1):
            sample = copy.deepcopy(old)
            sid = f"{prefix}_{idx:03d}"
            set_paths(sample, dim, metric, sid, "ti2v")
            c = core(metric, sample, idx)
            write_fields(sample, c, "ti2v")
            set_qs(sample, metric, c)
            new.append(sample)
    else:
        bases = [s for s in samples if s["generation_mode"] == "t2v"]
        if metric == "AVT4_Dense_Prompt_Compliance" and not any(s["prompt_family"] == "dense_timeline_script" for s in bases):
            for i, old in enumerate(bases[:8], start=1):
                sample = copy.deepcopy(old)
                sample["prompt_family"] = "dense_timeline_script"
                sample["language"] = "zh" if i % 2 else "en"
                bases.append(sample)
        append_family_bases(bases, metric)
        new, cores = [], []
        for idx, old in enumerate(bases, start=1):
            sample = copy.deepcopy(old)
            sid = f"{prefix}_{idx:03d}"
            set_paths(sample, dim, metric, sid, "t2v")
            c = core(metric, sample, idx)
            write_fields(sample, c, "t2v")
            set_qs(sample, metric, c)
            cores.append(c)
            new.append(sample)
        offset = len(bases)
        for pair_idx, old in enumerate(bases, start=1):
            sample = copy.deepcopy(old)
            sid = f"{prefix}_{offset + pair_idx:03d}"
            set_paths(sample, dim, metric, sid, "ti2v")
            c = cores[pair_idx - 1]
            write_fields(sample, c, "ti2v")
            set_qs(sample, metric, c)
            new.append(sample)

    data["samples"] = new
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    for json_path in sorted(ROOT.rglob("*.json")):
        refine_file(json_path)


if __name__ == "__main__":
    main()
