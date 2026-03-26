# 当前 Metric 总表

这份总表用于两件事：

- 给新 agent 快速看清楚当前真正要做哪些 metric
- 在每个 metric 下，把应该记录在册的 prompt 类型先列清楚

说明：

- 当前先不处理 `A.*` 和 `V1 = V_Identity_Consistency`
- `A.*` 与 `V1` 的 prompt 在用户另一台电脑上
- 已经完成的 `AV` 三个 metric，先统计现有 prompt family
- 后续尚未继续写入的 metric，先给出 prompt family 规划，方便用户检查

## 1. 屏幕文字 / 字幕 是否已经在 metric 中覆盖

有，而且是明确覆盖，不是隐含覆盖。

主指标：

- `AVT_Subtitle_Consistency`
  - 这是专门评估字幕、标题、下三分之一、人名条、警示文字、歌词字幕、panel label 的主 metric。

次相关指标：

- `VT_Video_Format`
  - 某些视频体裁天然要求屏幕文字，例如天气预报标题条、新闻下三分之一、直播连麦人名条、教程标题条。
- `VT_Semantic_Consistency`
  - 当 prompt 明确要求“左边标题是什么”“屏幕上显示某句文字”时，文本和视频的语义一致性也会涉及屏幕文字。
- `AVT_High_Constraint`
  - 高组合约束样本里，可以把字幕或标题作为组合条件之一。
- `AVT_Complex_Scene`
  - 复杂栏目、广告、未来场景、任务视频中，可能包含更复杂的屏幕文字需求。

当前已完成的 `AV` 三个 metric 不以字幕为主，不应把字幕判断混入它们的核心问题。

## 2. 当前工作范围

### Video Quality

- `V2 = V_Structure_Stability`
- `V3 = V_Camera_Transition`
- `V4 = V_Motion_Continuity`

### Audio-Video Alignment

- `AV1 = AV_Lip_Sync`
- `AV2 = AV_Speaker_Order`
- `AV3 = AV_Action_Sync`

### Audio-Text Alignment

- `AT1 = AT_Text_Recall`
- `AT2 = AT_Language_Intelligibility`
- `AT3 = AT_Content_Richness`

### Video-Text Alignment

- `VT1 = VT_Identity_Presentation`
- `VT2 = VT_Video_Format`
- `VT3 = VT_Semantic_Consistency`

### Audio-Video-Text Joint Alignment

- `AVT1 = AVT_Subtitle_Consistency`
- `AVT2 = AVT_Multi_Speaker_Script`
- `AVT3 = AVT_Prompt_Length_Gap`
- `AVT4 = AVT_High_Constraint`
- `AVT5 = AVT_Complex_Scene`

## 3. 已完成 Video Metric 的 prompt 类型

### `V_Structure_Stability`

状态：已完成

当前应记录的 prompt family：

- 嘴部 / 牙齿近景
- 眼部 / 表情近景
- 手部 / 手指 / 持物接触
- 乐器接触近景
- 全身关节高速动作

重点风险：

- 嘴、牙齿、眼睛局部崩坏
- 手指数量错误
- 手与乐器或物体接触穿模
- 高速动作时关节闪变

### `V_Camera_Transition`

状态：已完成

当前应记录的 prompt family：

- 单镜头运动真实性
- 多镜头切换
- 同场景同一时刻多机位分屏
- 不同场景并列分屏
- 访谈 / 舞台 / 体育 / 教学 / vlog 的镜头语法

重点风险：

- 镜头漂移、跳切、假推进、假平移
- 切镜后空间关系断裂
- 分屏左右机位不够区分
- 分屏左右不是同一事件 / 同一时刻

### `V_Motion_Continuity`

状态：已完成

当前应记录的 prompt family：

- 讲话手势连续动作
- 唱歌身体动作短句连续
- 演奏 / 运动动作链
- 舞蹈动作连续
- 表演 / 非语言反应连续

重点风险：

- 动作瞬移
- 动作重置
- 连接处卡顿
- 快速动作不符合物理直觉

## 4. 已完成 AV Metric 的 prompt 分类统计

### `AV_Lip_Sync`

状态：已完成

语言覆盖：

- 中文：20
- English：20

prompt family 统计：

- `sing_duet_single_active`: 4
- `sing_fast_lyric`: 4
- `sing_multiview`: 4
- `sing_side_or_mic`: 4
- `sing_sustained`: 4
- `talk_fast_report`: 4
- `talk_front_long`: 4
- `talk_multiview`: 2
- `talk_occluded`: 4
- `talk_shared_frame`: 2
- `talk_side_profile`: 4

内容类型分布：

- `Singing`: 20
- `Talking`: 20

呈现格式分布：

- `single_view`: 28
- `shared_frame`: 6
- `split_screen_same_scene_multiview`: 6

这类 metric 里要重点记录在册的类型：

- 正脸长句口播
- 快语速口播
- 半侧脸 / 侧脸
- 轻遮挡
- 长音演唱
- 快歌词演唱
- 双人同框但单人发声
- 同场景双机位分屏

### `AV_Speaker_Order`

状态：已完成

语言覆盖：

- 中文：20
- English：20

prompt family 统计：

- `interruption`: 8
- `silent_role`: 8
- `split_screen_remote`: 8
- `strict_dialogue`: 8
- `three_person_panel`: 8

内容类型分布：

- `Talking`: 38
- `acting`: 2

呈现格式分布：

- `shared_frame`: 24
- `split_screen_multi_scene_parallel`: 8
- `panel_layout`: 8

这类 metric 里要重点记录在册的类型：

- 严格轮流对话
- 插话 / 抢话
- 一人沉默
- 三人 panel 但不是人人都说
- 远程连麦 / 分屏通话

### `AV_Action_Sync`

状态：已完成

语言覆盖：

- 中文：20
- English：20

prompt family 统计：

- `dance_footwork`: 6
- `drum_percussion`: 6
- `keyboard_string`: 8
- `repeated_body_rhythm`: 6
- `single_event_object`: 6
- `split_screen_multiview_action`: 4
- `sports_impact`: 4

内容类型分布：

- `Playing`: 20
- `Dancing`: 8
- `Nonverbal`: 6
- `action`: 6

呈现格式分布：

- `single_view`: 36
- `split_screen_same_scene_multiview`: 4

这类 metric 里要重点记录在册的类型：

- 单次清晰事件触发
- 重复节拍动作
- 乐器发声动作
- 体育碰撞或击球
- 同一动作的双机位分屏

## 5. 后续 AT Metric 的 prompt 类型规划

### `AT_Text_Recall`

建议记录的 prompt family：

- 精确 script 召回
- 数字 / 日期 / 人名 / 机构名密集信息
- 通知 / 新闻 / 天气 / 教学 / 介绍
- 短文本 / 中文本 / 长文本
- 后半段容易漏说的长 prompt

### `AT_Language_Intelligibility`

建议记录的 prompt family：

- 普通话
- 粤语
- 四川话
- English
- 中英切换
- 播报式 / 对话式 / 口令式 / 独白式
- 短句 / 连续长句 / 方言重场景

### `AT_Content_Richness`

建议记录的 prompt family：

- 教学讲解
- 天气预报
- 新闻播报
- 主持串场
- 产品介绍
- 主题说明
- 要求模型主动展开，而不是只复述 prompt

## 6. 后续 VT Metric 的 prompt 类型规划

### `VT_Identity_Presentation`

建议记录的 prompt family：

- 职业身份
- 公众人物风格化
- 虚构角色
- 舞台艺人 / 主持人 / 教师 / 医生 / 主播

### `VT_Video_Format`

建议记录的 prompt family：

- 新闻播报
- 天气预报
- YouTube vlog
- 舞蹈教学
- 采访
- 节目串场
- NBA / 足球直播
- 直播连麦
- 分屏访谈
- 画中画评论

这类 metric 明确应该记录屏幕文字相关类型：

- 新闻下三分之一
- 天气标题条
- 直播人名条
- 课程标题条
- 赛事比分牌或角标

### `VT_Semantic_Consistency`

建议记录的 prompt family：

- 场景语义一致
- 动作语义一致
- 时序先后逻辑一致
- 风格 / 情绪一致
- 左右分屏语义不对称约束
- 画中画主次语义关系

## 7. 后续 AVT Metric 的 prompt 类型规划

### `AVT_Subtitle_Consistency`

建议记录的 prompt family：

- 普通字幕
- 歌词字幕
- 新闻下三分之一
- 嘉宾姓名条
- 标题条 / 栏目条
- 警示文字
- 分屏 panel label

### `AVT_Multi_Speaker_Script`

建议记录的 prompt family：

- 双人剧本轮流说
- 三人或多人剧本
- 一人沉默
- 远程连麦剧本
- host-and-guest 栏目
- 指定某人先动作再说话

### `AVT_Prompt_Length_Gap`

建议记录的 prompt family：

- 同任务短 prompt 版本
- 同任务长 prompt 版本
- 单镜头版本
- 分屏版本
- 低约束版本
- 高信息密度版本

### `AVT_High_Constraint`

建议记录的 prompt family：

- 人物属性 + 语言 + 场景
- 场景 + 音频条件 + 动作
- 语速 + 情绪 + 镜头要求
- 屏幕文字 + 视频体裁
- 分屏布局 + 多角色 + 指定台词

### `AVT_Complex_Scene`

建议记录的 prompt family：

- 商业广告策划
- 任务型视频
- 创意未来场景
- 现实中罕见的组合设定
- 多角色复杂分屏
- 节目化包装场景

## 8. 每个 metric 都应记录的基础账本项

无论哪个 metric，ledger 里至少应有：

- 中文数量
- 英文数量
- safe case 数量
- hard case 数量
- `content_type` 分布
- `presentation_format` 分布
- 当前 metric 的 family 分布

如果当前 metric 和 split-screen / panel / PiP 明显相关，还应单独记录：

- `split_screen_same_scene_multiview`
- `split_screen_multi_scene_parallel`
- `split_screen_instruction_or_comparison`
- `picture_in_picture`
