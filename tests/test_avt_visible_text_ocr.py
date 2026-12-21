from __future__ import annotations

import pytest

pytest.importorskip("transformers")

import unittest

from eval_lib.experts.avt_visible_text_ocr import best_candidate


class BestCandidateTest(unittest.TestCase):
    def test_exact_target_inside_full_frame_ocr_text(self) -> None:
        candidate, status = best_candidate(
            [{"text": "HP 100 | QUEST: FiND GATE | minimap"}],
            "QUEST: FIND GATE",
        )

        self.assertEqual(status, "exact")
        self.assertIn("QUEST", candidate or "")

    def test_exact_chinese_target_with_ocr_spacing(self) -> None:
        _, status = best_candidate([{"text": "caption: 第 三 步"}], "第三步")

        self.assertEqual(status, "exact")

    def test_layout_separated_target_tokens_with_ocr_noise(self) -> None:
        candidate, status = best_candidate(
            [{"text": "reporter TODAY] unrelated marks (MENU! lower third"}],
            "TODAY MENU",
        )

        self.assertEqual(status, "exact")
        self.assertIn("TODAY", candidate or "")

    def test_layout_token_match_requires_target_order(self) -> None:
        _, status = best_candidate(
            [{"text": "MENU appears before TODAY"}],
            "TODAY MENU",
        )

        self.assertEqual(status, "wrong")

    def test_substantial_truncated_target_is_partial(self) -> None:
        _, status = best_candidate([{"text": "RUNNING"}], "RUNNING TESTS")

        self.assertEqual(status, "partial")

    def test_unrelated_text_is_wrong(self) -> None:
        _, status = best_candidate([{"text": "SYSTEM READY"}], "RUNNING TESTS")

        self.assertEqual(status, "wrong")


if __name__ == "__main__":
    unittest.main()
