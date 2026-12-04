import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_state import RunState, read_run_state


class JournalTests(unittest.TestCase):
    def test_live_journal_and_snapshot_agree_at_each_transition(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            states = [RunState(root / name, list("abcdefg"), journal=journal)
                      for name, journal in (("snapshot.json", False), ("series.json", True))]

            def compare():
                self.assertEqual(read_run_state(states[0].path), read_run_state(states[1].path))

            compare()
            for key in "abcde":
                for state in states:
                    with state.case(key):
                        pass
                compare()
            for state in states:
                with self.assertRaises(KeyboardInterrupt), state.running(), state.case("f"):
                    raise KeyboardInterrupt
                with self.assertRaises(ValueError), state.case("g"):
                    raise ValueError
                state.defer_pending("budget")
                with self.assertRaises(ValueError):
                    state.finish()
            compare()

    def test_truncated_tail_and_duplicate(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "run_state.json"
            state = RunState(path, ["a", "b", "c"], journal=True)
            for key in state.cases:
                with state.case(key):
                    pass
            self.assertEqual(json.loads(path.read_text())["counts"]["completed"]["charts"], 2)
            committed = state.events.read_bytes()
            expected = read_run_state(path)
            self.assertEqual(expected["counts"]["completed"], {"charts": 3, "questions": 6})
            state.events.write_bytes(committed + committed.splitlines(keepends=True)[-1] + b'{"seq":')
            self.assertEqual(read_run_state(path), expected)
            state.events.write_bytes(committed + committed.splitlines(keepends=True)[-1].replace(b'completed', b'failed'))
            with self.assertRaises(ValueError):
                read_run_state(path)
            state.events.write_bytes(committed)
            state.finish()
            self.assertEqual(read_run_state(path)["status"], "complete")
