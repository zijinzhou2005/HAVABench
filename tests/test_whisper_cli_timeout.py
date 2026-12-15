from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval_lib.experts.at2_language_intelligibility_asr import run_whisper_cli


class WhisperCliTimeoutTest(unittest.TestCase):
    def test_timeout_is_forwarded_to_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            audio_path = root / "sample.wav"
            audio_path.touch()
            output_dir = root / "output"

            def fake_run(cmd, **kwargs):
                self.assertEqual(kwargs["timeout"], 17)
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "sample.json").write_text(
                    json.dumps({"text": "hello"}),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with patch(
                "eval_lib.experts.at2_language_intelligibility_asr.subprocess.run",
                side_effect=fake_run,
            ):
                result = run_whisper_cli(
                    whisper_bin="/unused/whisper",
                    audio_path=audio_path,
                    output_dir=output_dir,
                    model="tiny",
                    model_dir=root / "models",
                    device="cpu",
                    language="en",
                    overwrite=False,
                    timeout_sec=17,
                )

            self.assertEqual(result["text"], "hello")


if __name__ == "__main__":
    unittest.main()
