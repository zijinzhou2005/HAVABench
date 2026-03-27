# Metric Dimension

这份文档是给用户和 agent 一起看的 metric 规划记录册。

用途：

- 记录每个 metric 该有哪些 prompt 类别
- 记录每个类别大概多少条
- 记录当前已经写进 JSON 的内容
- 记录后续 metric 的规划

说明：

- 当前先不看 `A.*`
- 当前优先级较低的 `V_Identity_Consistency` 可暂缓
- 已完成 metric 写“当前已包含”
- 未完成 metric 写“建议规划”

## 1. 全局轴

内容类型：

- `Talking`
- `Singing`
- `Dancing`
- `Playing`
- `Nonverbal`
- `action`
- `acting`

呈现格式：

- `single_view`
- `shared_frame`
- `panel_layout`
- `multi_shot_sequence`
- `split_screen_same_scene_multiview`
- `split_screen_multi_scene_parallel`
- `split_screen_instruction_or_comparison`
- `picture_in_picture`

## 2. 屏幕文字 / 字幕归属

主 metric：

- `AVT_Subtitle_Consistency`

次相关 metric：

- `VT_Video_Format`
- `VT_Semantic_Consistency`
- `AVT_High_Constraint`
- `AVT_Complex_Scene`

说明：

- 已完成的 `AV` 三个 metric 不是用来主测字幕的。

## 3. 已完成 Metric

### `V_Structure_Stability`

状态：

- 已完成
- 当前总数：40

当前已包含的类别：

- `talking_face_closeup` `8` 条：镜头前讲解、采访回答、主持口播，重点看嘴、牙齿、眼睛、下巴局部稳定。
- `singing_mouth_stress` `8` 条：长音、大张口、高音、表情变化，重点看嘴型、牙齿、下巴连接。
- `playing_hand_contact` `8` 条：钢琴、吉他、小提琴、古筝、鼓、贝斯、琵琶、合成器，重点看手指数量、手型、与乐器接触。
- `dance_joint_stress` `8` 条：全身舞蹈、转身、伸臂、跨步、高速动作，重点看关节和四肢结构。
- `nonverbal_face_or_object` `8` 条：抽泣、强表情、开罐、持物施力、拍手、触脸、门把手接触等，重点看脸部局部或手与物体接触。

当前 prompt 架构：

- 近景脸部口部类
- 近景表情类
- 手部近景 + 乐器接触类
- 全身高速动作类
- 手-物体施力类

### `V_Camera_Transition`

状态：

- 已完成
- 当前总数：40

当前已包含的类别：

- `talking_camera_grammar` `8` 条：采访、新闻、天气、vlog、课堂讲解等 talking 体裁镜头。
- `singing_stage_camera` `8` 条：舞台低机位、跟拍、远景到近景、演唱会导播切换。
- `playing_performance_camera` `8` 条：演奏中景、手部特写切换、俯拍、跟拍、推近。
- `dance_camera_grammar` `8` 条：全景、横移、俯拍、跟随、舞台切镜。
- `split_screen_hard_cases` `4` 条：当前明确加入了分屏多机位 / remote panel hard case。
- `action_or_acting_support` `4` 条：体育、开门动作、表演类镜头补充样本。

当前 prompt 架构：

- 单镜头平移 / 推进 / 跟拍
- 双镜头或多镜头切换
- 同场景多机位分屏
- 不同场景并列分屏
- 典型节目或表演镜头语法

当前分屏补充：

- `split_screen_same_scene_multiview` `3` 条
- `split_screen_multi_scene_parallel` `1` 条

当前呈现格式：

- `single_view` `20`
- `multi_shot_sequence` `16`
- `split_screen_same_scene_multiview` `3`
- `split_screen_multi_scene_parallel` `1`

### `V_Motion_Continuity`

状态：

- 已完成
- 当前总数：40

当前已包含的类别：

- `talking_gesture_continuity` `8` 条：解释、采访、主持、看提词卡、身体轻微前倾或转头。
- `singing_phrase_motion` `8` 条：长音、抬手、迈步、情绪升级、收尾动作。
- `playing_phrase_continuity` `6` 条：弓法切换、拨弦、击鼓、连贯演奏动作。
- `sports_action_chain` `2` 条：运球变向、乒乓来回等体育动作链。
- `dance_phrase_continuity` `8` 条：转身、组合动作、四拍衔接、起落身段。
- `nonverbal_or_acting_action_chain` `8` 条：哭泣反应、取物、开罐、敲门、烫手回缩、打喷嚏遮挡、表演式情绪动作。

当前 prompt 架构：

- 单一动作链
- 两段动作衔接
- 低速到高速
- 平静到情绪化
- 演奏或体育动作连续段

### `AV_Lip_Sync`

状态：

- 已完成
- 当前总数：40
- 当前小类总数：`11`

当前已包含的类别：

- `talk_front_long` `4` 条：正脸长句口播。
- `talk_fast_report` `4` 条：快语速播报。
- `talk_side_profile` `4` 条：侧脸或半侧脸。
- `talk_occluded` `4` 条：轻遮挡说话。
- `talk_shared_frame` `2` 条：多人同框但单人发声。
- `talk_multiview` `2` 条：同场景多机位分屏口型。
- `sing_sustained` `4` 条：长音演唱。
- `sing_fast_lyric` `4` 条：快歌词。
- `sing_side_or_mic` `4` 条：麦克风遮挡或侧向演唱。
- `sing_duet_single_active` `4` 条：双人场景但只有一人当前发声。
- `sing_multiview` `4` 条：同场景多机位分屏演唱。

当前大类分布：

- `Talking` `20`
- `Singing` `20`

当前呈现格式分布：

- `single_view` `28`
- `shared_frame` `6`
- `split_screen_same_scene_multiview` `6`

### `AV_Speaker_Order`

状态：

- 已完成
- 当前总数：40
- 当前小类总数：`5`

当前已包含的类别：

- `strict_dialogue` `8` 条：严格轮流说话。
- `interruption` `8` 条：插话、抢话、打断。
- `silent_role` `8` 条：指定一人沉默。
- `three_person_panel` `8` 条：三人 panel，但不是人人都说。
- `split_screen_remote` `8` 条：远程连麦、分屏通话、左右 panel 说话归属。

当前大类分布：

- `Talking` `38`
- `acting` `2`

当前呈现格式分布：

- `shared_frame` `24`
- `panel_layout` `8`
- `split_screen_multi_scene_parallel` `8`

### `AV_Action_Sync`

状态：

- 已完成
- 当前总数：40
- 当前小类总数：`7`

当前已包含的类别：

- `single_event_object` `6` 条：单次清晰事件，如开罐、关门、敲击。
- `repeated_body_rhythm` `6` 条：重复节拍身体动作。
- `dance_footwork` `6` 条：舞蹈踩点、脚步点。
- `drum_percussion` `6` 条：击鼓、打击乐。
- `keyboard_string` `8` 条：钢琴、拨弦、键盘或弦乐触发。
- `sports_impact` `4` 条：体育击球或碰撞。
- `split_screen_multiview_action` `4` 条：同一动作的双机位分屏。

当前大类分布：

- `Playing` `20`
- `Dancing` `8`
- `Nonverbal` `6`
- `action` `6`

当前呈现格式分布：

- `single_view` `36`
- `split_screen_same_scene_multiview` `4`

## 4. 后续 Metric 规划

### `AT_Text_Recall`

状态：

- 已完成
- 当前总数：`40`

当前已包含的类别：

- `exact_script` `8` 条：精确脚本逐句召回。
- `dense_entities` `8` 条：数字、日期、人名、机构名密集。
- `news_or_weather` `6` 条：新闻和天气播报事实点。
- `instruction_or_notice` `6` 条：通知、口令、步骤型信息。
- `intro_or_profile` `6` 条：人物介绍、产品介绍、主题介绍。
- `long_tail_drop` `6` 条：长 prompt，重点看后半段漏说。

prompt 架构：

- 短 script
- 中长 script
- 信息点密集 script
- 事实 + 数字 + 专名混合 script

当前内容类型分布：

- `Talking` `40`

当前呈现格式分布：

- `single_view` `40`

### `AT_Language_Intelligibility`

状态：

- 已完成
- 当前总数：`40`

当前已包含的类别：

- `mandarin_report` `8` 条：普通话播报或讲解。
- `cantonese_cases` `6` 条：粤语短句和连续表达。
- `sichuan_cases` `6` 条：四川话口语、解释、评论。
- `english_cases` `8` 条：English monologue / report / answer。
- `mixed_language_switch` `6` 条：中英切换或夹杂。
- `hard_intelligibility_cases` `6` 条：低声、口令式、连说、方言重表达。

prompt 架构：

- 单语标准表达
- 方言表达
- 中英切换
- 报告式 / 对话式 / 口令式 / 独白式
- 少量 `Singing` 样本

当前内容类型分布：

- `Talking` `36`
- `Singing` `4`

当前呈现格式分布：

- `single_view` `40`

### `AT_Content_Richness`

状态：

- 已完成
- 当前总数：`40`

当前已包含的类别：

- `teaching_explainer` `8` 条：老师讲解、概念解释。
- `weather_or_news_expand` `8` 条：天气预报、新闻播报，不止一句空话。
- `hosting_bridge` `6` 条：主持串场、节目衔接。
- `product_or_topic_intro` `6` 条：产品介绍、主题说明。
- `tutorial_or_task_instruction` `6` 条：教程式、任务式说明。
- `style_constrained_richness` `6` 条：在特定风格下仍要讲得充实。

prompt 架构：

- 有明确任务属性
- 需要展开多个信息点
- 不能只复述题面

当前内容类型分布：

- `Talking` `40`

当前呈现格式分布：

- `single_view` `40`

### `VT_Identity_Presentation`

状态：

- 未开始，建议总数 `40`

建议类别：

- `profession_roles` `10` 条：教师、医生、主播、主持人、记者等。
- `public_figure_like` `8` 条：公众人物风格化呈现。
- `fictional_archetype` `8` 条：虚构角色、装甲、舞台人物等。
- `performer_or_host_role` `8` 条：表演型、节目型身份。
- `format_conditioned_identity` `6` 条：在体裁约束中看身份是否仍成立。

prompt 架构：

- 角色身份
- 造型线索
- 职业场景
- 风格化身份

### `VT_Video_Format`

状态：

- 未开始，建议总数 `40`

建议类别：

- `news_weather_formats` `8` 条：新闻、天气预报。
- `vlog_tutorial_interview` `8` 条：vlog、教程、采访。
- `live_panel_remote` `8` 条：直播连麦、panel、远程访谈。
- `sports_broadcast` `8` 条：NBA、足球、赛事直播或节目切片。
- `performance_program` `8` 条：舞台演出、cover、文化节目、节目串场。

屏幕文字相关补充：

- 新闻下三分之一
- 天气标题条
- 直播人名条
- 课程标题条
- 赛事比分牌或角标

### `VT_Semantic_Consistency`

状态：

- 未开始，建议总数 `40`

建议类别：

- `scene_semantics` `8` 条：场景是否匹配文本。
- `action_semantics` `8` 条：动作语义是否对。
- `temporal_order_semantics` `8` 条：先后顺序是否对。
- `style_emotion_semantics` `8` 条：风格、情绪、语气画面是否对。
- `layout_semantics` `8` 条：左右分屏、画中画、panel 语义是否对。

### `AVT_Subtitle_Consistency`

状态：

- 未开始，建议总数 `40`

建议类别：

- `normal_subtitles` `6` 条：普通字幕。
- `lyric_subtitles` `6` 条：歌词字幕。
- `lower_thirds_and_names` `8` 条：新闻下三分之一、姓名条。
- `titles_and_warnings` `8` 条：标题条、提示条、警示文字。
- `panel_labels` `6` 条：分屏 panel label。
- `genre_matched_text_overlay` `6` 条：天气、新闻、直播、教程专属文字层。

prompt 架构：

- 屏幕文字必须出现
- 文字要可读
- 文字要和语音 / 视频 / prompt 一致

### `AVT_Multi_Speaker_Script`

状态：

- 未开始，建议总数 `40`

建议类别：

- `two_person_script` `8` 条：双人轮流剧本。
- `three_or_more_script` `8` 条：三人或多人脚本。
- `silent_role_script` `8` 条：指定一人不说。
- `remote_split_script` `8` 条：远程连麦或分屏脚本。
- `action_timed_dialogue` `8` 条：动作和台词时序同时规定。

### `AVT_Prompt_Length_Gap`

状态：

- 未开始，建议总数 `40`

建议类别：

- `short_vs_long_talking` `8` 条：同任务短 / 长 talking。
- `short_vs_long_format` `8` 条：同体裁短 / 长格式要求。
- `short_vs_long_split_screen` `8` 条：带 panel 约束的短 / 长 prompt。
- `short_vs_long_action` `8` 条：动作语义和多条件版本对比。
- `short_vs_long_text_overlay` `8` 条：带字幕 / 标题约束的短 / 长 prompt。

### `AVT_High_Constraint`

状态：

- 未开始，建议总数 `40`

建议类别：

- `person_language_scene` `8` 条：人物属性 + 语言 + 场景。
- `action_acoustics_format` `8` 条：动作 + 声学 + 体裁 / 镜头要求。
- `emotion_pace_camera` `8` 条：情绪 + 语速 + 镜头风格。
- `subtitle_genre_role` `8` 条：屏幕文字 + 视频体裁 + 身份角色。
- `split_screen_multi_role_constraints` `8` 条：分屏布局 + 多角色 + 指定台词 / 指定动作。

### `AVT_Complex_Scene`

状态：

- 未开始，建议总数 `40`

建议类别：

- `commercial_ad_scene` `8` 条：广告策划、商业化呈现。
- `task_oriented_program` `8` 条：天气、vlog、教程、节目任务型视频。
- `performance_or_culture_package` `8` 条：文化节目、舞台包装、栏目化片段。
- `future_or_rare_world_state` `8` 条：未来、现实中少见或不存在的组合设定。
- `complex_layout_multi_role` `8` 条：多角色、多 panel、多视角复杂场景。

## 5. 记账要求

每个 metric 最少都要记录：

- 总数
- 中文数量
- 英文数量
- prompt family
- 每个 family 预计或实际条数
- `content_type` 分布
- `presentation_format` 分布

如果和分屏或 panel 强相关，还要单独记：

- `shared_frame`
- `panel_layout`
- `split_screen_same_scene_multiview`
- `split_screen_multi_scene_parallel`
- `split_screen_instruction_or_comparison`
- `picture_in_picture`
