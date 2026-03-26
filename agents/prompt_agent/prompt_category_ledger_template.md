# Prompt Category Ledger Template

Use this before writing the final JSON for one metric.

Metric:

Target prompt count:

Default question count policy:

## Category Plan

| Category family | Planned count | Current count | Notes |
| --- | ---: | ---: | --- |
| Chinese |  |  |  |
| English |  |  |  |
| Hard cases |  |  |  |
| Safe / simple cases |  |  |  |

Add metric-specific rows below. Examples:

- content-type buckets
- scene buckets
- presentation-format buckets
- split-screen buckets
- temporal difficulty buckets
- multi-person vs single-person buckets

## Split-Screen / Multi-View Plan

Only fill this if relevant to the metric.

| Format family | Planned count | Current count | Notes |
| --- | ---: | ---: | --- |
| split_screen_same_scene_multiview |  |  |  |
| split_screen_multi_scene_parallel |  |  |  |
| split_screen_instruction_or_comparison |  |  |  |
| picture_in_picture |  |  |  |

## Review Checklist

- Did this metric stay focused on its own failure mode?
- Is Chinese / English balance acceptable?
- Did we avoid overusing generic safe samples?
- Are split-screen or multi-view cases included only where they help the metric?
- Are most prompts using 3 questions?
- Are 4-5 question items reserved for genuinely denser prompts?
