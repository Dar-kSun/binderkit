"""Reading and checking calibration-registry contributions.

The format and the reasoning behind each required field are in
`docs/CALIBRATION_REGISTRY.md`. This module is the part of that document a
machine can run: it reads a contribution file and says what is wrong with it
before it is sent anywhere.

There is no service, no upload and no network call here, by design
(`docs/SPEC_CALIBRATION_LAYER.md` section 2.4: design the format and the
contribution path now, build the service only once the single-campaign version
is in use). A pull request is the contribution path.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "binderkit-calibration-contribution/2"

#: Version 1 carried scores and outcomes but no filter ledger. It is read for
#: the error message only: a version 1 file is rejected with an explanation,
#: not silently upgraded, because the field it lacks is the one the whole
#: format exists to collect. No contribution in version 1 was ever received.
SCHEMA_V1 = "binderkit-calibration-contribution/1"

#: A target with fewer designs than this cannot support a calibration level and
#: drags the grouped fit around, so it is rejected rather than quietly carried.
MIN_DESIGNS_PER_TARGET = 20

REQUIRED_TOP = ("schema", "campaign_id", "licence", "score_method", "assay", "selection", "designs")
REQUIRED_SCORE_METHOD = ("name", "predictor", "version")
REQUIRED_ASSAY = ("method", "adjudication")
#: Required as *keys*. `null` and `[]` are valid values and mean "nothing was
#: filtered"; an absent key means "we did not record it", which is different
#: and is rejected. See `docs/CALIBRATION_REGISTRY.md`.
REQUIRED_SELECTION = ("pre_filtered_on", "stages")
#: Each stage's own required keys. `column` and `threshold` are not required,
#: because a stage can be a manual or structural step with no column behind it,
#: but the counts are: a ledger without them cannot be checked or compared.
REQUIRED_STAGE = ("name", "n_in", "n_out")
REQUIRED_DESIGN = ("target", "score", "bound")

#: Anything that looks like a protein sequence does not belong in a
#: contribution: the format exists so a lab can sharpen a public curve without
#: publishing its designs, and a stray sequence column defeats that silently.
_SEQUENCE_LIKE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{20,}$", re.IGNORECASE)
_SEQUENCE_KEYS = ("sequence", "seq", "aa", "protein", "fasta")


@dataclass
class ValidationResult:
    """What is wrong with a contribution, and whether it can be used."""

    path: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_designs: int = 0
    n_targets: int = 0
    n_bound: int = 0
    n_stages: int = 0

    @property
    def ok(self) -> bool:
        """True when nothing would block a merge."""
        return not self.errors

    def render(self) -> str:
        """A human-readable report."""
        head = (
            f"{self.path}: {'PASSED' if self.ok else 'FAILED'} "
            f"({self.n_designs} designs, {self.n_targets} targets, {self.n_bound} bound, "
            f"{self.n_stages} filter stage(s))"
        )
        lines = [head]
        lines += [f"  error:   {e}" for e in self.errors]
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def _looks_like_sequence(value: object) -> bool:
    return isinstance(value, str) and bool(_SEQUENCE_LIKE.match(value.strip()))


def _check_stages(r: ValidationResult, stages: object) -> None:
    """Check a contributed filter ledger, in place on `r`.

    The ledger is the field this format exists to collect
    (`docs/SPEC_CAMPAIGN_REPORT.md` section 4.5), so it is checked as hard as
    the scores are: each stage names itself and its counts, the counts form a
    chain, and a recorded threshold is one `binderkit.campaign` can read. An
    empty list is valid and means nothing was filtered.
    """
    from binderkit.campaign import parse_threshold

    if not isinstance(stages, list):
        r.errors.append(
            "selection.stages must be a list of filter stages, or [] to mean nothing was "
            "filtered. See docs/CALIBRATION_REGISTRY.md."
        )
        return
    if not stages:
        r.warnings.append(
            "selection.stages is empty, which records that nothing was filtered. If the "
            "pool was filtered and the stages were simply not kept, say so in "
            "selection.notes rather than leaving the list empty: an empty ledger is read "
            "as a claim."
        )
        return

    r.n_stages = len(stages)
    previous_out: int | None = None
    for i, stage in enumerate(stages):
        where = f"selection.stages[{i}]"
        if not isinstance(stage, dict):
            r.errors.append(f"{where} must be an object")
            previous_out = None
            continue
        for key in REQUIRED_STAGE:
            if stage.get(key) is None:
                r.errors.append(
                    f"{where}.{key} is missing. A stage without its counts cannot be "
                    "compared with anyone else's, which is the point of recording it."
                )
        n_in, n_out = stage.get("n_in"), stage.get("n_out")
        ok_counts = isinstance(n_in, int) and isinstance(n_out, int)
        if not ok_counts:
            if n_in is not None and not isinstance(n_in, int):
                r.errors.append(f"{where}.n_in must be an integer")
            if n_out is not None and not isinstance(n_out, int):
                r.errors.append(f"{where}.n_out must be an integer")
        elif n_out > n_in:
            r.errors.append(
                f"{where} reports {n_out} surviving out of {n_in}. A filter cannot "
                "return more designs than it was given."
            )
        if ok_counts and previous_out is not None and n_in != previous_out:
            r.errors.append(
                f"{where}.n_in is {n_in} but the previous stage reported {previous_out} "
                "surviving. A ledger whose stages do not chain describes two different "
                "campaigns, and there is no way to tell from here which one is this file."
            )
        previous_out = n_out if ok_counts else None

        threshold = stage.get("threshold")
        if threshold is not None and parse_threshold(threshold) is None:
            r.errors.append(
                f"{where}.threshold {threshold!r} cannot be read. Write one comparison "
                "against one number, such as '>= 0.6'; it is matched against a closed "
                "list of comparisons and never evaluated as an expression."
            )
        if threshold is not None and not stage.get("column"):
            r.warnings.append(
                f"{where} records a threshold but no column, so nobody can tell what the "
                "threshold was applied to."
            )


def validate(payload: dict, *, path: str = "<memory>") -> ValidationResult:
    """Check a parsed contribution against the format.

    Parameters
    ----------
    payload
        The parsed JSON contribution.
    path
        Name to report against.

    Returns
    -------
    ValidationResult
        Errors block a merge; warnings do not, but each names something the
        curve will be less able to say because of it.
    """
    r = ValidationResult(path=path)

    if not isinstance(payload, dict):
        r.errors.append("the top level must be a JSON object")
        return r

    for key in REQUIRED_TOP:
        if key not in payload:
            r.errors.append(f"missing required field {key!r}")
    if payload.get("schema") == SCHEMA_V1:
        r.errors.append(
            f"schema is {SCHEMA_V1!r}, which carried no filter ledger. Add "
            "selection.stages and set the schema to "
            f"{SCHEMA!r}; see docs/CALIBRATION_REGISTRY.md. The ledger is not "
            "optional detail: a hit rate without the filtering that produced it "
            "is the thing this format exists to stop being published."
        )
    elif payload.get("schema") not in (None, SCHEMA):
        r.errors.append(f"schema is {payload['schema']!r}, expected {SCHEMA!r}")

    sm = payload.get("score_method")
    if isinstance(sm, dict):
        for key in REQUIRED_SCORE_METHOD:
            if not sm.get(key):
                r.errors.append(
                    f"score_method.{key} is missing or empty. A score cannot be merged "
                    "with another campaign's without it: the same metric from two "
                    "predictor versions is two different quantities."
                )
    elif "score_method" in payload:
        r.errors.append("score_method must be an object")

    assay = payload.get("assay")
    if isinstance(assay, dict):
        for key in REQUIRED_ASSAY:
            if not assay.get(key):
                r.errors.append(f"assay.{key} is missing or empty")
        if assay.get("n_vendors") in (None, 1):
            r.warnings.append(
                "one vendor: there is no measured label ceiling for this campaign, so its "
                "designs carry an unknown amount of assay disagreement. The reference "
                "campaign's two vendors agreed 89% of the time."
            )
    elif "assay" in payload:
        r.errors.append("assay must be an object")

    selection = payload.get("selection")
    if isinstance(selection, dict):
        empty_value = {"pre_filtered_on": "null", "stages": "[]"}
        for key in REQUIRED_SELECTION:
            if key not in selection:
                r.errors.append(
                    f"selection.{key} is required as a key. Use {empty_value[key]} to mean "
                    "'nothing was filtered'; an absent key means 'not recorded', which "
                    "cannot be merged because a screened and an unscreened pool calibrate "
                    "differently."
                )
        if selection.get("pre_filtered_on"):
            r.warnings.append(
                f"pool pre-filtered on {selection['pre_filtered_on']!r}: usable, and "
                "recorded, but the resulting curve does not transfer to an unscreened "
                "pipeline."
            )
        if "stages" in selection:
            _check_stages(r, selection["stages"])
    elif "selection" in payload:
        r.errors.append("selection must be an object")

    designs = payload.get("designs")
    if not isinstance(designs, list) or not designs:
        r.errors.append("designs must be a non-empty list")
        return r

    per_target: dict[str, int] = {}
    n_bound = 0
    for i, d in enumerate(designs):
        where = f"designs[{i}]"
        if not isinstance(d, dict):
            r.errors.append(f"{where} must be an object")
            continue
        for key in REQUIRED_DESIGN:
            if key not in d:
                r.errors.append(f"{where} is missing {key!r}")
        target = d.get("target")
        if isinstance(target, str) and target:
            per_target[target] = per_target.get(target, 0) + 1
        elif "target" in d:
            r.errors.append(f"{where}.target must be a non-empty string")
        score = d.get("score")
        if score is not None and not isinstance(score, int | float):
            r.errors.append(f"{where}.score must be a number, got {type(score).__name__}")
        bound = d.get("bound")
        if not isinstance(bound, bool):
            if "bound" in d:
                r.errors.append(
                    f"{where}.bound must be true or false. An unmeasured or inconclusive "
                    "design is left out of the file, not recorded as false."
                )
        elif bound:
            n_bound += 1
        for key, value in d.items():
            if key.lower() in _SEQUENCE_KEYS or _looks_like_sequence(value):
                r.errors.append(
                    f"{where}.{key} looks like a sequence. Contributions carry scores and "
                    "outcomes only; see docs/CALIBRATION_REGISTRY.md."
                )

    r.n_designs = len(designs)
    r.n_targets = len(per_target)
    r.n_bound = n_bound

    for target, n in sorted(per_target.items()):
        if n < MIN_DESIGNS_PER_TARGET:
            r.errors.append(
                f"target {target!r} has {n} design(s); at least {MIN_DESIGNS_PER_TARGET} are "
                "needed, because a target too small to estimate a rate on still gets a "
                "whole vote in every grouped resample."
            )
    if n_bound == 0:
        r.errors.append("no design is recorded as bound; a calibration needs both outcomes")
    elif n_bound == r.n_designs:
        r.errors.append("every design is recorded as bound; a calibration needs both outcomes")
    last_out = _final_survivors(payload)
    if last_out is not None and last_out != r.n_designs:
        r.warnings.append(
            f"the last filter stage reports {last_out} surviving but the file carries "
            f"{r.n_designs} design(s). That is normal if only the designs with outcomes "
            "are contributed, and it is recorded rather than treated as an error -- but "
            "the hit rate anyone computes from this file is conditional on whatever "
            "selected those designs out of the survivors, so say what that was in "
            "selection.notes."
        )
    if r.n_targets == 1:
        r.warnings.append(
            "one target: this contribution adds designs but not independence, which is the "
            "quantity the curve is short of. A campaign against several targets is worth "
            "far more."
        )
    return r


def _final_survivors(payload: dict) -> int | None:
    """How many designs the last recorded stage says survived, or None."""
    selection = payload.get("selection")
    if not isinstance(selection, dict):
        return None
    stages = selection.get("stages")
    if not isinstance(stages, list) or not stages:
        return None
    last = stages[-1]
    if not isinstance(last, dict):
        return None
    n_out = last.get("n_out")
    return n_out if isinstance(n_out, int) else None


def validate_file(path: Path | str) -> ValidationResult:
    """Read and validate a contribution file.

    A parse failure is returned as an error rather than raised, so a caller can
    report every problem with a batch of files in one pass.
    """
    p = Path(path)
    r = ValidationResult(path=str(p))
    if not p.is_file():
        r.errors.append("no such file")
        return r
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        r.errors.append(f"{type(exc).__name__}: {exc}")
        return r
    return validate(payload, path=str(p))
