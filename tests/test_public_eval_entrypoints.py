from pathlib import Path

from eval_tools.qwen_avt_two_stage_judge import TASKS
from eval_tools.qwen_specialized_metric_judge import METRICS as SPECIALIZED_METRICS


ROOT = Path(__file__).resolve().parents[1]


def test_specialized_judge_covers_single_model_metrics() -> None:
    expected = {
        "A2",
        "AV1",
        "AV2",
        "AV3",
        "V1",
        "V2",
        "V3",
        "VT1",
        "VT2",
        "VT3",
        "VT4",
    }
    assert expected.issubset(SPECIALIZED_METRICS)
    for short in expected:
        metric_id = SPECIALIZED_METRICS[short].metric_id
        prompt = ROOT / "data" / "prompts" / SPECIALIZED_METRICS[short].dimension / f"{metric_id}.json"
        assert prompt.is_file(), prompt


def test_avt_two_stage_judge_covers_avt1_to_avt5_with_dense_judge() -> None:
    expected_tasks = {"visible_text", "format_fidelity", "rare_scene", "ui_layout"}
    assert expected_tasks.issubset(TASKS)
    assert (ROOT / "src/eval_tools/qwen_dense_prompt_judge.py").is_file()
    for task in expected_tasks:
        assert (ROOT / TASKS[task]["prompt_json"]).is_file()


def test_public_scripts_exist() -> None:
    for relative in (
        "scripts/download_models.sh",
        "scripts/serve_qwen3_omni_vllm.sh",
        "scripts/run_metric_eval.sh",
        "scripts/run_qwen_specialized_metric_judge.sh",
    ):
        assert (ROOT / relative).is_file(), relative
