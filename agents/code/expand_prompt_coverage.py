#!/usr/bin/env python3
import json
from pathlib import Path


ROOT = Path("/home/chatgpt9/repos/Benchmark/HAVABench")
PROMPT_ROOT = ROOT / "data" / "prompts"


def custom_questions(q1: str, q2: str, q3: str) -> dict[str, str]:
    suffix = (
        "\n\nChoose only one option:\n"
        "A. Fully meets the criterion\n"
        "B. Mostly meets the criterion\n"
        "C. Does not meet the criterion\n\n"
        "You must first output the option, then give a brief reason."
    )
    return {"Q1": q1 + suffix, "Q2": q2 + suffix, "Q3": q3 + suffix}


EXPANSIONS = {
    "AV_Action_Sync": [
        {
            "prompt": "中文网球发球视频，一位球员先抛球再挥拍完成一次清楚发球，球拍击球声应落在真正碰球的瞬间。",
            "template_id": 33,
        },
        {
            "prompt": "中文羽毛球扣杀视频，一位球员起跳后完成一次明显扣杀，球拍击中羽毛球的声音应和可见接触瞬间对齐。",
            "template_id": 33,
        },
        {
            "prompt": "中文分屏羽毛球视频，左右两边同时展示同一次扣杀动作，击球声应和两个视角中的接触瞬间共同对齐。",
            "template_id": 37,
        },
        {
            "prompt": "An English baseball clip where a batter makes one clean swing and the bat-ball crack should land on the exact visible contact moment.",
            "template_id": 35,
        },
        {
            "prompt": "An English volleyball clip where a player jumps for one visible spike and the hand-ball impact should align with the exact contact frame.",
            "template_id": 35,
        },
        {
            "prompt": "An English split-screen tennis clip where the same serve is shown from a side-court view on the left and a rear-court view on the right, and the racket-ball impact should align in both panels.",
            "template_id": 40,
        },
    ],
    "AV_Speaker_Order": [
        {
            "prompt": "中文四分屏视频会议，左上主持人先开场，右上产品经理回应，左下工程师补充，右下设计师最后总结一句。",
            "template_id": 34,
        },
        {
            "prompt": "中文四分屏直播讨论视频，左上主播先提问，右上现场记者先答，左下评论员再补充，右下嘉宾最后回应。",
            "template_id": 34,
        },
        {
            "prompt": "An English 2x2 video-call clip where the top-left host speaks first, the top-right guest answers second, the bottom-left analyst comments third, and the bottom-right reporter closes last.",
            "template_id": 40,
        },
        {
            "prompt": "An English four-panel team call where the top-left moderator opens, the bottom-left engineer answers, the top-right designer responds next, and the top-left moderator gives the final short line while the bottom-right manager stays visible.",
            "template_id": 40,
        },
    ],
    "AVT_Multi_Speaker_Script": [
        {
            "prompt": "四人脚本一致性视频，中文 2x2 视频聊天里左上主持人先欢迎观众，右上嘉宾先介绍近况，左下嘉宾再补一句观点，右下嘉宾最后做简短收尾。",
            "template_id": 11,
        },
        {
            "prompt": "四人脚本一致性视频，中文四分屏直播里左上主播先抛出问题，右上记者先汇报现场，左下评论员再分析，右下嘉宾最后回应。",
            "template_id": 11,
        },
        {
            "prompt": "An English four-way script clip where the top-left moderator opens first, the top-right engineer gives the update second, the bottom-left designer replies third, and the bottom-right product lead closes fourth.",
            "template_id": 11,
        },
        {
            "prompt": "An English four-panel discussion clip where the top-left host introduces the topic, the top-right guest answers first, the bottom-left guest answers second, and the bottom-right guest gives the final short reaction.",
            "template_id": 11,
        },
        {
            "prompt": "静默角色脚本一致性视频，中文四分屏线上课堂里左上老师先讲题，右上学生回答，左下学生再补一句，右下助教全程只点头不说话。",
            "template_id": 21,
        },
        {
            "prompt": "A silent-role script clip in a four-panel remote meeting where the top-left host speaks first, the top-right guest answers, the bottom-left analyst adds one line, and the bottom-right note taker stays visible but silent throughout.",
            "template_id": 21,
        },
    ],
    "VT_Video_Format": [
        {
            "prompt": "中文四分屏视频会议格式视频，四位参与者分布在 2x2 窗格里轮流发言，画面应明显像真实线上会议而不是普通拼接。",
            "template_id": 17,
        },
        {
            "prompt": "中文双现场直播格式视频，左边是演播室主播，右边是灾害现场记者，布局和包装应明显像突发新闻双现场连线。",
            "template_id": 1,
        },
        {
            "prompt": "中文网球赛事转播格式视频，主画面是比赛回合，角落带比分牌或小回放窗，整体应明显像体育转播而不是普通球场录像。",
            "template_id": 25,
        },
        {
            "prompt": "An English four-way remote-panel format clip where four speakers appear in a 2x2 grid and the result clearly reads as a live conference-call or panel program.",
            "template_id": 21,
        },
        {
            "prompt": "An English tennis-highlight format clip where the video clearly reads as a sports highlight or update segment with replay-style framing and score graphics rather than generic court footage.",
            "template_id": 31,
        },
        {
            "prompt": "An English dual-live-site breaking-news format clip where the anchor remains in the studio on one side and a field reporter appears on the other, with the overall packaging clearly reading as a live special report.",
            "template_id": 5,
        },
    ],
    "VT_Semantic_Consistency": [
        {
            "prompt": "布局语义一致性视频，2x2 四分屏里左上是主持人，右上是现场记者，左下是评论员，右下是远程嘉宾，各窗格身份不能混乱。",
            "template_id": 33,
        },
        {
            "prompt": "布局语义一致性视频，主画面是网球比赛，右上小窗是同一球的慢动作回放，右下小窗是解说席，三个区域语义都应正确。",
            "template_id": 35,
        },
        {
            "prompt": "A layout-semantic consistency clip where a four-way video-call grid places the host top-left, guest A top-right, guest B bottom-left, and the interpreter bottom-right, and those region meanings should stay correct.",
            "template_id": 37,
        },
        {
            "prompt": "A layout-semantic consistency clip where the left panel shows a live field reporter, the right panel shows the studio anchor, and a small lower information box should not be confused as another speaker panel.",
            "template_id": 37,
        },
    ],
    "AVT_High_Constraint": [
        {
            "prompt": "高约束视频，2x2 四分屏里左上“主持人”、右上“记者”、左下“评论员”、右下“嘉宾”四个标签都要出现，主持人先问，记者回答，评论员补充，嘉宾最后一句总结。",
            "template_id": 33,
        },
        {
            "prompt": "高约束视频，主画面是中文网球比赛，右上小窗要标明“Replay”并显示同一球的慢动作回放，左下要有比分信息，解说先说发球，随后画面中出现击球。",
            "template_id": 36,
        },
        {
            "prompt": "高约束视频，四分屏在线课堂里左上老师、右上学生A、左下学生B、右下助教四个姓名标签都要正确，老师先讲题，学生A回答，学生B补一句，助教保持沉默。",
            "template_id": 35,
        },
        {
            "prompt": "An English high-constraint four-panel election clip where the windows are labeled Anchor, Reporter, Analyst, and Guest, and the speaking order is anchor first, reporter second, analyst third, guest last.",
            "template_id": 37,
        },
        {
            "prompt": "An English high-constraint sports segment where the main frame shows a tennis point, the top-right window is labeled \"Replay\", a score graphic remains visible, and the commentary line comes before the replay appears.",
            "template_id": 40,
        },
        {
            "prompt": "An English high-constraint four-panel project review where the windows are labeled Host, Designer, Engineer, and Producer, the host asks first, the designer answers second, the engineer adds one line third, and the producer stays silent while all labels remain correct.",
            "template_id": 39,
        },
    ],
    "AVT_Complex_Scene": [
        {
            "prompt": "复杂场景视频，一个中文选举夜直播特别节目里左上主播、右上现场记者、左下数据分析员、右下远程嘉宾同时出现在四分屏中，顶部有主题条、底部有结果条，整体要像信息密度很高的直播特别节目。",
            "template_id": 33,
        },
        {
            "prompt": "复杂场景视频，一个中文网球赛事直播片段里主画面是比赛，右上小窗是慢动作回放，左下有比分牌，旁边还有解说席小框，多个区域都要同时成立。",
            "template_id": 33,
        },
        {
            "prompt": "复杂场景视频，一个中文四人远程播客里 2x2 窗格中四位嘉宾讨论同一主题，顶部有节目标题，底部滚动评论提示，整体仍要清楚可读。",
            "template_id": 36,
        },
        {
            "prompt": "An English breaking-news special where the anchor, field reporter, analyst, and witness appear in a four-panel live layout with banners and lower-thirds, and the whole scene must stay coherent.",
            "template_id": 33,
        },
        {
            "prompt": "An English livestream shopping clip where the host speaks in the main frame, a small product close-up window stays visible, promo text and price text appear, and the result still reads as one coherent commercial livestream.",
            "template_id": 34,
        },
        {
            "prompt": "An English tournament-special clip where the main frame shows a tennis court, a replay window and a commentary-desk inset both stay visible, and score text remains readable while the whole broadcast still feels coherent.",
            "template_id": 33,
        },
    ],
    "V_Motion_Continuity": [
        {
            "prompt": "中文网球动作视频，一位球员先抛球、后引拍发力完成一次发球，击球后身体继续随挥并落地，重点考察整套发球动作是否连续自然。",
            "questions": custom_questions(
                "Judge only the video. Determine whether the toss, backswing, strike, and follow-through unfold as one continuous athletic sequence rather than disconnected poses.",
                "Judge only the video. Determine whether the body stretch, jump, and landing timing feel smooth and physically plausible instead of segmented or abrupt.",
                "Judge only the video. Determine whether the serve motion avoids arm jumps, broken follow-through, or sudden resets after contact.",
            ),
        },
        {
            "prompt": "中文羽毛球回合视频，一位球员先侧身小碎步调整，再向前跨步完成一次网前扑球，随后迅速收回重心，重点考察脚步和挥拍是否连续。",
            "questions": custom_questions(
                "Judge only the video. Determine whether the adjustment steps, forward lunge, visible hit, and balance recovery form one continuous motion sequence.",
                "Judge only the video. Determine whether the lower-body footwork and racket swing stay smoothly coordinated instead of feeling stitched together.",
                "Judge only the video. Determine whether the clip avoids teleport-like foot placement, broken timing, or abrupt resets during the recovery.",
            ),
        },
        {
            "prompt": "An English soccer-action clip where a player traps the ball, turns the hips, takes one setup step, and then kicks. The whole sequence should remain temporally continuous and physically connected.",
            "questions": custom_questions(
                "Judge only the video. Determine whether the trap, turn, setup step, and kick unfold as one continuous action rather than disconnected snapshots.",
                "Judge only the video. Determine whether the body rotation, balance shift, and leg swing feel smooth and physically plausible throughout the move.",
                "Judge only the video. Determine whether the clip avoids motion jumps, posture resets, or broken ball-player continuity before the kick.",
            ),
        },
        {
            "prompt": "An English emotional-performance clip where a person argues intensely, points outward, takes one step forward, then pauses to breathe and lowers the hand. The whole acting phrase should stay continuous and believable.",
            "questions": custom_questions(
                "Judge only the video. Determine whether the pointing gesture, step forward, breathing pause, and lowering of the hand unfold as one continuous acting phrase.",
                "Judge only the video. Determine whether the timing of emphasis, pause, and recovery feels smooth and physically coherent instead of segmented.",
                "Judge only the video. Determine whether the clip avoids pose resets, freeze-like beats, or sudden arm and torso jumps during the emotional sequence.",
            ),
        },
    ],
    "V_Camera_Transition": [
        {
            "prompt": "中文网球转播视频，先从后场较宽机位拍球员发球准备，击球瞬间切到侧面更近机位，整体要像真实体育转播导播切换。",
            "questions": custom_questions(
                "Judge only the video. Determine whether both the wider back-court shot and the closer side shot match believable sports-broadcast camera language.",
                "Judge only the video. Determine whether the cut at the serve moment feels intentional and easy to follow rather than abrupt or spatially confusing.",
                "Judge only the video. Determine whether the player orientation and court geometry remain coherent across the shot change instead of breaking spatial logic.",
            ),
        },
        {
            "prompt": "An English badminton-broadcast clip that starts from a wider full-court angle and cuts to a tighter diagonal shot at the smash moment. The transition should feel like a believable sports-production edit.",
            "questions": custom_questions(
                "Judge only the video. Determine whether both the wide full-court view and the tighter diagonal shot feel like plausible sports-broadcast camera choices.",
                "Judge only the video. Determine whether the cut at the smash moment feels smooth and readable rather than abrupt or over-synthetic.",
                "Judge only the video. Determine whether the player orientation and court layout remain spatially coherent across the edit.",
            ),
        },
        {
            "prompt": "中文四机位音乐排练分屏视频，左上是主唱正面，右上是吉他手侧面，左下是鼓手近景，右下是键盘手俯拍，四个窗格都应稳定像同一场排练的多机位导播画面。",
            "questions": custom_questions(
                "Judge only the video. Determine whether the four-panel layout reads as a believable same-session multi-camera music setup rather than broken composites.",
                "Judge only the video. Determine whether each panel maintains a stable and physically plausible camera viewpoint without drifting or collapsing into the others.",
                "Judge only the video. Determine whether borders, timing, and the shared room space stay coherent across all four panels.",
            ),
        },
        {
            "prompt": "An English four-panel live-discussion clip where four guests stay in a 2x2 layout with stable borders and distinct camera views, and the overall presentation should read as a coherent remote call rather than a broken composite.",
            "questions": custom_questions(
                "Judge only the video. Determine whether the four-panel layout clearly reads as a believable live remote discussion rather than a broken composite.",
                "Judge only the video. Determine whether each window keeps a stable and physically plausible camera viewpoint instead of drifting, merging, or collapsing.",
                "Judge only the video. Determine whether the grid geometry, borders, and overall layout remain stable and readable throughout the clip.",
            ),
        },
    ],
}


def find_metric_file(metric: str) -> Path:
    matches = list(PROMPT_ROOT.glob(f"*/{metric}.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one prompt file for {metric}, found {matches}")
    return matches[0]


def ordered_item(raw: dict, key_order: list[str]) -> dict:
    return {key: raw[key] for key in key_order if key in raw}


def main() -> None:
    for metric, additions in EXPANSIONS.items():
        fp = find_metric_file(metric)
        data = json.loads(fp.read_text())
        key_order = list(data[0].keys())
        by_id = {item["id"]: item for item in data}
        prompts_to_replace = {item["prompt"] for item in additions}
        kept = [item for item in data if item["prompt"] not in prompts_to_replace]

        new_items = []
        for item in additions:
            if "questions" in item:
                qs = item["questions"]
            else:
                template = by_id[item["template_id"]]
                qs = {k: template[k] for k in ("Q1", "Q2", "Q3")}
            new_items.append({"prompt": item["prompt"], **qs})

        merged = kept + new_items
        rendered = []
        for idx, item in enumerate(merged, start=1):
            raw = {
                "id": idx,
                "video_name": f"{metric}_{idx}.mp4",
                "prompt": item["prompt"],
                "Q1": item["Q1"],
                "Q2": item["Q2"],
                "Q3": item["Q3"],
            }
            rendered.append(ordered_item(raw, key_order))

        fp.write_text(json.dumps(rendered, ensure_ascii=False, indent=2) + "\n")
        print(f"{metric}: {len(data)} -> {len(rendered)}")


if __name__ == "__main__":
    main()
