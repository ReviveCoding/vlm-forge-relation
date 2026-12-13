"""Counterfactual family inventories, pixel structure and matched differentiable objectives."""

from itertools import permutations
from .core import digest, require

ARMS = ("A", "B", "B_repeat", "C", "D", "E", "structure", "zero_residual", "zero_structure")
PROMPTS = ('g3q:extrema:1', 'g3q:extrema:2')
OPEN_PROMPTS = ('g3q:open-extrema:1', 'g3q:open-extrema:2')
OPEN_SLOT_PROMPTS = ('g3q:open-slots:1', 'g3q:open-slots:2', 'g3q:open-slots:3', 'g3q:open-slots:4')
SLOT_PROMPTS = ('g3q:slots:1', 'g3q:slots:2', 'g3q:slots:3', 'g3q:slots:4')


def panel_size(panel):
    families = {"smoke": 1, "development": 12, "independent": 24}[panel]
    charts = families * 24 * 2 * 2
    return dict(families=families, charts=charts, questions=2 * charts)


def panel_cases(panel, seed):
    from binding_pilot import cases, ORDERED_SLOTS

    if panel != "independent":
        yield from cases(panel_size(panel)["families"])
        return
    import random

    for family in range(24):
        rng = random.Random(digest([seed, "heldout_geometry", family]))
        hi, lo = ORDERED_SLOTS[family // 2]
        middle = [s for s in range(4) if s not in (hi, lo)]
        rng.shuffle(middle)
        low = rng.randint(65, 108)
        high = rng.randint(208, 267)
        widths = [rng.randrange(32, 65, 2) for _ in range(4)]
        for gap, n in (("near", 2), ("far", 20)):
            values = [0] * 4
            for s, v in zip((hi, lo, *middle), (high, low, low + n, high - n)):
                values[s] = v
            for style in ("upright", "slanted"):
                for mapping in permutations(range(4)):
                    yield dict(
                        id=digest([seed, family, gap, style, mapping]),
                        family=family,
                        role="heldout_development",
                        gap=gap,
                        style=style,
                        mapping=mapping,
                        values=values,
                        slots=[hi, lo],
                        widths=widths,
                    )


def intervention(case, kind, permutation=(1, 2, 3, 0)):
    changed = dict(case)
    if kind == "relabel":
        changed["mapping"] = [permutation[c] for c in case["mapping"]]
    elif kind == "reorder":
        changed["values"] = [case["values"][s] for s in permutation]
        changed["slots"] = [permutation.index(s) for s in case["slots"]]
    elif kind == "restyle":
        changed["style"] = "slanted" if case["style"] == "upright" else "upright"
    else:
        raise ValueError("unknown counterfactual")
    changed["id"] = digest([case["id"], kind, permutation])
    return changed


def pixel_structure(image):
    """Detect slot positions and compare visible binary glyph shapes with the known four-letter templates."""
    import numpy as np
    from PIL import Image
    from binding_pilot import GLYPHS

    a = np.asarray(image.convert("RGB")).astype(int)
    ink = np.ptp(a, axis=-1) > 40
    x = np.flatnonzero(ink.sum(axis=0) > 3)
    runs = np.split(x, np.where(np.diff(x) > 1)[0] + 1) if len(x) else []
    if len(runs) != 4:
        return dict(status="no_four_boxes", slots=[-1, -1], scores=[[0.0] * 4 for _ in range(4)])
    lengths = []
    scores = []
    readable = []
    templates = [np.array([[int(c) for c in row] for row in glyph]) for glyph in GLYPHS]
    centers = [int(np.mean(r)) for r in runs]
    edges = [0, *[(a + b) // 2 for a, b in zip(centers, centers[1:])], image.width]
    for i, run in enumerate(runs):
        yy = np.where(ink[:, run].any(axis=1))[0]
        lengths.append(int(yy[-1] - yy[0] + 1))
        dark = a[int(yy[-1]) + 4 :, edges[i] : edges[i + 1]].max(axis=2) < 130
        y, x = np.where(dark)
        if not len(y):
            readable.append(False)
            scores.append([0.0] * 4)
            continue
        crop = dark[y.min() : y.max() + 1, x.min() : x.max() + 1]
        scaled = (
            np.asarray(Image.fromarray((crop * 255).astype("uint8")).resize((5, 7), Image.Resampling.BOX))
            / 255.0
        )
        scores.append([-float(np.square(scaled - t).mean()) for t in templates])
        readable.append(True)
    from .reading import extrema

    slots = extrema(lengths)
    status = "unreadable" if not all(readable) else "pixel_tie" if -1 in slots else "ok"
    return dict(status=status, slots=slots, scores=scores, lengths=lengths)


def structure_mapping(structure, known_permutation):
    scores = structure["scores"]
    local = [max(range(4), key=r.__getitem__) for r in scores]
    if structure["status"] != "ok":
        return [None] * 4
    if known_permutation:
        mapping = max(permutations(range(4)), key=lambda m: sum(row[j] for row, j in zip(scores, m)))
    else:
        mapping = local
    return mapping


def decode_structure(structure, known_permutation):
    mapping = structure_mapping(structure, known_permutation)
    return [mapping[i] if i in range(4) else None for i in structure["slots"]]


def objective(
    arm,
    ext,
    slots,
    truth_ext,
    truth_slots,
    perm,
    struct=None,
    residual=None,
    bound=1.0,
    scale=1.0,
    repetitions=None,
):
    """First axis contains the two views; the permutation maps old letter index to new."""
    import torch.nn.functional as F

    require(arm in ARMS and ext.shape == (2, 2, 4) and slots.shape == (2, 4, 4), "invalid binding logits")
    require(
        sorted(perm) == list(range(4)) and truth_slots.shape == (2, 4) and truth_ext.shape == (2, 2),
        "invalid training targets",
    )
    ce = lambda x, y: F.cross_entropy(x.reshape(-1, 4), y.reshape(-1))
    if arm == "A":
        return ce(ext[:, 0], truth_ext[:, 0])
    if arm == "B":
        return ce(ext, truth_ext)
    if arm == "B_repeat":
        require(
            repetitions is not None and repetitions.shape == (2, 6, 4), "six real prompt exposures required"
        )
        return ce(repetitions, truth_ext.repeat(1, 3))
    effective = slots
    if arm in ("E", "structure", "zero_residual", "zero_structure"):
        require(
            struct is not None
            and residual is not None
            and struct.shape == residual.shape == slots.shape
            and bound >= 0
            and scale > 0,
            "invalid structural scores",
        )
        effective = (0 if arm == "zero_structure" else scale) * struct
        effective = effective + (0 if arm in ("structure", "zero_residual") else bound) * residual.tanh()
    loss = ce(ext, truth_ext) + ce(effective, truth_slots)
    if arm == "D":
        # q_new[perm[old]] must agree with p_old for the same physical slot.
        p = effective[0].softmax(-1)
        q = effective[1].softmax(-1)[:, list(perm)]
        m = (p + q) / 2
        loss += 0.5 * (
            (p * (p.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(-1).mean()
            + (q * (q.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(-1).mean()
        )
    return loss


def promotion_decision(seed_results, read_roster):
    from .retention import matches_roster

    if not isinstance(seed_results, dict) or set(seed_results) != {"17", "37"}:
        return dict(advance=False)
    registered_digest = None
    for seed, r in seed_results.items():
        if not isinstance(r, dict) or not (
            r.get("seed") == int(seed)
            and r.get("evidence_population")
            and r.get("candidate_checkpoint")
            and r.get("comparison_arms")
            and r.get("heldout_paired_gain", 0) > 0
            and r.get("retention_n") == 118
            and r.get("changed_labels_gain", 0) > 0
        ):
            return dict(advance=False)
        rows = r.get("retention")
        if registered_digest is None:
            registered_digest = read_roster()
        if not matches_roster(rows, registered_digest):
            return dict(advance=False, reason="retention_roster_unverified")
        if not all(type(row.get(key)) is bool for row in rows for key in ("base", "candidate")):
            return dict(advance=False, reason="retention_outcomes_unverified")
        gain = sum(int(row["candidate"]) - int(row["base"]) for row in rows)
        if type(r.get("retention_gain")) is not int or gain != r["retention_gain"]:
            return dict(advance=False, reason="retention_gain_differs")
        if gain < 0:
            return dict(advance=False, reason="retention_loss")
    a, b = seed_results["17"], seed_results["37"]
    return dict(
        advance=a["evidence_population"] == b["evidence_population"]
        and a["candidate_checkpoint"] != b["candidate_checkpoint"]
        and a["comparison_arms"] == b["comparison_arms"]
    )


def promote(seed_results, registered_digest=None):
    return promotion_decision(seed_results, lambda: registered_digest)["advance"]


def condition_from_diagnostics(arm, familiar, held=None, decoder="slot_head"):
    for data in (familiar, held) if held is not None else (familiar,):
        require(
            data["roles"]
            and set(data["roles"]) <= {"development", "heldout_development"}
            and data["alphabet"] == "permutation",
            "conditional evidence needs independent four-choice diagnostics",
        )
    if arm == "D":
        score = familiar["paired_counts"][decoder]
        return dict(
            role="development",
            evaluated_pairs=score.get("evaluated_pairs", 0),
            correspondence_errors=score.get("correspondence_errors", 0),
        )
    require(
        familiar["geometry_roles"] == ["familiar"]
        and held["geometry_roles"] == ["heldout"]
        and held["evaluation"] == familiar["evaluation"],
        "structural diagnostic sources differ",
    )
    return dict(
        role="development",
        familiar=familiar["paired_counts"]["image_table"],
        heldout=held["paired_counts"]["image_table"],
    )


def conditional_arm(arm, evidence):
    if arm == "D":
        return (
            evidence.get("role") == "development"
            and evidence.get("evaluated_pairs", 0) > 0
            and evidence.get("correspondence_errors", 0) > 0
        )
    if arm in ("E", "zero_residual", "zero_structure"):
        familiar = evidence.get("familiar", {})
        held = evidence.get("heldout", {})
        return (
            evidence.get("role") == "development"
            and familiar.get("registered", 0) > 0
            and held.get("registered", 0) > 0
            and familiar["complete"] > 0
            and familiar["complete"] / familiar["registered"] > held["complete"] / held["registered"]
        )
    return True
