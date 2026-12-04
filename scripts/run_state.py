"""Diagnostic accounting for active pilots; never a scientific score summary."""
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import uuid


def atomic_json(path, value):
    payload = json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            f.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def read_run_state(path):
    """Read live pilot diagnostics from either a full snapshot or a journaled run."""
    path = Path(path)
    state = json.loads(path.read_text(encoding="utf8"))
    journal = state.pop("journal", None)
    if journal is None:
        return state
    run = uuid.UUID(journal["run"]).hex
    rows = {row["id"]: row for row in state["cases"]}
    seen = {}
    with path.with_name(f"{path.stem}.{run}.jsonl").open("rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n"):
                break  # The writer has not committed this last line.
            event = json.loads(raw)
            seq = event["seq"]
            if event["run"] != run or type(seq) is not int or seq < 1:
                raise ValueError("Invalid pilot journal identity or sequence")
            if seq in seen:
                if seen[seq] != event:
                    raise ValueError("Conflicting pilot journal event")
                continue
            if seq != len(seen) + 1:
                raise ValueError("Missing pilot journal event")
            seen[seq] = event
            if seq <= journal["seq"]:
                continue
            for before, updated in event["changes"]:
                row = rows[updated["id"]]
                if row["state"] != before:
                    raise ValueError("Pilot journal does not match snapshot")
                row.update(updated)
                for label, delta in ((before, -1), (row["state"], 1)):
                    counts = state["counts"][label]
                    counts["charts"] += delta
                    counts["questions"] += 2 * delta
    if len(seen) < journal["seq"]:
        raise ValueError("Pilot journal ends before its snapshot")
    return state


class RunState:
    def __init__(self, path, keys, *, journal=False):
        self.path = path
        self.cases = {key: {"id": key, "state": "pending"} for key in keys}
        self.counts = Counter(pending=len(self.cases))
        self.run = uuid.uuid4().hex if journal else None
        self.seq = 0
        if journal:
            self.events = path.with_name(f"{path.stem}.{self.run}.jsonl")
            self.events.touch(exist_ok=False)
        self.status = "incomplete"
        self.error = None
        self.save()

    def save(self):
        atomic_json(self.path, {
            "kind": "pilot_diagnostics_v1", "status": self.status,
            "expected": {"charts": len(self.cases), "questions": 2 * len(self.cases)},
            "counts": {state: {"charts": self.counts[state], "questions": 2 * self.counts[state]}
                       for state in ("completed", "failed", "deferred", "pending")},
            "question_tasks": ["max", "min"],
            "cases": list(self.cases.values()), "run_error": self.error,
            **({"journal": {"run": self.run, "seq": self.seq}} if self.run else {}),
        })

    def _record(self, changes):
        if self.run and changes:
            event = {"run": self.run, "seq": self.seq + 1, "changes": changes}
            with self.events.open("ab") as f:
                f.write((json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n").encode())
                f.flush()
                os.fsync(f.fileno())
            self.seq += 1
        for before, row in changes:
            self.counts[before] -= 1
            self.counts[row["state"]] += 1
            self.cases[row["id"]] = row
        if not self.run or (self.seq > 0 and self.seq & (self.seq - 1) == 0):
            self.save()

    @contextmanager
    def case(self, key):
        try:
            yield
        except Exception as error:
            row = self.cases[key]
            self._record([(row["state"], dict(row, state="failed", error_type=type(error).__name__))])
            raise
        else:
            row = self.cases[key]
            self._record([(row["state"], dict(row, state="completed"))])

    def defer_pending(self, reason):
        self._record([("pending", dict(row, state="deferred", reason=reason))
                      for row in self.cases.values() if row["state"] == "pending"])

    @contextmanager
    def running(self):
        try:
            yield
        except BaseException as error:
            # Interruptions without a completed checkpoint remain pending, not failed.
            self.error = type(error).__name__
            self.save()
            raise

    def finish(self):
        if any(row["state"] != "completed" for row in self.cases.values()):
            raise ValueError("Cannot complete a run with unfinished cases")
        self.status = "complete"
        self.save()
