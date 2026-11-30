from pathlib import Path
import hashlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from study import questions
from verify_results import main as verify_scorecards


class PublishedInputs(unittest.TestCase):
    def test_scorecards(self):
        self.assertEqual(verify_scorecards(), dict(chartqa_cohort_question_rows=386,
                         publisher_paired_questions=86, font_permutation_charts=144, retention_fits=21))

    def test_registered_wording_is_checked(self):
        key = "g3q:test"
        value = "test-item"
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "fixture.json"
            path.write_text(json.dumps({key: value}))
            pins = {key: hashlib.sha256(value.encode()).hexdigest()}
            with patch.object(questions, "_pins", return_value=pins), patch.dict(os.environ, G3_QUESTION_BANK=str(path)):
                questions._registered_items.cache_clear()
                self.assertEqual(questions.resolve(key), value)
                path.write_text(json.dumps({key: "changed"}))
                questions._registered_items.cache_clear()
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    questions.resolve(key)
        self.assertEqual(questions.resolve("caller-item"), "caller-item")
