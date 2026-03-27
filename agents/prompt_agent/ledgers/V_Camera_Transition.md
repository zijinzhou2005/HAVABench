# V_Camera_Transition

Target prompt count: 40

Question policy: Mostly 3 questions; use 4 when the prompt includes cut-based transitions or harder multiview layouts.

## Language Coverage

- Chinese: 20
- English: 20

## Family Counts

- `talking_camera_grammar`: 8
- `singing_stage_camera`: 8
- `playing_performance_camera`: 8
- `dance_camera_grammar`: 8
- `split_screen_hard_cases`: 4
- `action_or_acting_support`: 4

## Content Type Counts

- `Talking`: 10
- `Singing`: 8
- `Playing`: 9
- `Dancing`: 8
- `Nonverbal`: 1
- `action`: 3
- `acting`: 1

## Presentation Format Counts

- `single_view`: 20
- `multi_shot_sequence`: 16
- `split_screen_same_scene_multiview`: 3
- `split_screen_multi_scene_parallel`: 1

## Sample Structure Notes

- `talking_camera_grammar`
  - interview, street interview, weather, news, vlog, classroom explanation
- `singing_stage_camera`
  - low-angle push-in, follow-shot, overhead establish, concert cut, arc move
- `playing_performance_camera`
  - overhead-to-oblique keyboard, instrument close-up cut, dolly-in, horizontal overhead move
- `dance_camera_grammar`
  - wide full-body, overhead floor-pattern shot, side-follow, wide-to-medium program cut
- `split_screen_hard_cases`
  - same-scene dual-angle interview, remote split-screen panel, same-scene piano multiview, same-scene sports multiview
- `action_or_acting_support`
  - door-action cut, reaction push-in, shot-reverse-shot acting, sports close-follow cut
