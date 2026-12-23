"""Immutable evaluation plans and their exact, externally graded outcomes."""

from typing import Annotated, Literal

from pydantic import Field, StrictBool, field_validator, model_validator

from .behavior import Split, Trials, paired_evaluation
from .experiments import Matrix, Spec

Name = Annotated[str, Field(strict=True, max_length=256, pattern=r"\S")]
ID = Annotated[str, Field(strict=True, pattern="^[0-9a-f]{64}$")]
Item = Annotated[str, Field(strict=True, max_length=64, pattern=r"\S")]


class Manifest(Spec):
    schema_version: Literal["weightlab.manifest.v1"] = "weightlab.manifest.v1"
    model_revision: Name
    tokenizer_revision: Name
    dataset: Name
    dataset_revision: Name
    split: Split
    item_ids: Annotated[list[Item], Field(min_length=1, max_length=4096)]
    seed: Annotated[int, Field(strict=True, ge=0, le=2**53 - 1)]
    precision: Name
    grading_rule: Name
    trials: Trials = 1
    patch: ID | None = None
    intervention: Name | None = None
    control_experiment_id: ID | None = None
    checkpoint_sha256: ID | None = None

    @model_validator(mode="after")
    def validate_target(self):
        if (self.patch is None) == (self.intervention is None):
            raise ValueError("Specify exactly one saved patch or external intervention")
        return self

    @field_validator("item_ids")
    @classmethod
    def unique(cls, ids):
        if len(set(ids)) != len(ids):
            raise ValueError("Expected unique item IDs")
        return ids


class Grade(Spec):
    baseline: StrictBool
    edited: StrictBool


Grades = Annotated[dict[Item, Grade], Field(min_length=1, max_length=4096)]


def _record(lab, key, expected):
    kind, body = lab.record(key)
    if kind != expected:
        raise ValueError(f"Expected {expected} ID")
    return body


def _verify_target(lab, plan):
    # Full reads are opt-in: a large checkpoint may span hundreds of shards.
    if plan.checkpoint_sha256 is not None and (
        lab.models["base"].content_digest()["content_sha256"] != plan.checkpoint_sha256
    ):
        raise ValueError("Checkpoint content digest mismatch")
    if plan.patch is None:
        return None
    recipe = _record(lab, plan.patch, "patch")
    lab.read(Matrix(**recipe["target"], patch=plan.patch))
    return recipe


def create(lab, manifest):
    _verify_target(lab, manifest)
    body = manifest.model_dump(mode="json")
    key = lab.save("manifest", body)
    return {
        "manifest_id": key,
        "checkpoint": lab.identity,
        "items": len(manifest.item_ids),
    }


def _summary(plan, grades):
    if set(grades) != set(plan.item_ids):
        raise ValueError("Grades must cover exactly the declared item IDs")
    return paired_evaluation(
        [grades[k].baseline for k in plan.item_ids],
        [grades[k].edited for k in plan.item_ids],
        plan.split,
        plan.trials,
    )


def record(lab, manifest_id, grades):
    plan = Manifest(**_record(lab, manifest_id, "manifest"))
    summary = _summary(plan, grades)
    _verify_target(lab, plan)
    body = {
        "schema_version": "weightlab.outcomes.v1",
        "manifest_id": manifest_id,
        "grades": {k: g.model_dump() for k, g in grades.items()},
        "summary": summary,
    }
    return {
        "outcome_id": lab.save("outcomes", body),
        "manifest_id": manifest_id,
        "summary": summary,
    }


def export(lab, manifest_id, outcome_id=None):
    manifest = _record(lab, manifest_id, "manifest")
    plan = Manifest(**manifest)
    outcomes = None
    if outcome_id is not None:
        outcomes = _record(lab, outcome_id, "outcomes")
        if outcomes["manifest_id"] != manifest_id:
            raise ValueError("Outcomes belong to a different manifest")
    return {
        "schema_version": "weightlab.report.v1",
        "checkpoint": lab.identity,
        "checkpoint_scope": lab.models["base"].summary()["identity_scope"],
        "manifest_id": manifest_id,
        "manifest": manifest,
        "patch_recipe": _verify_target(lab, plan),
        "outcome_id": outcome_id,
        "outcomes": outcomes,
    }


def register(server, lab, read, save):
    @server.tool(annotations=save)
    def save_manifest(manifest: Manifest) -> dict[str, object]:
        """Persist a versioned paired evaluation plan with unique item IDs and a saved patch or external intervention."""
        return create(lab, manifest)

    @server.tool(annotations=save)
    def save_outcomes(manifest_id: ID, grades: Grades) -> dict[str, object]:
        """Persist strict baseline/edited booleans keyed by every planned item ID. Computes paired statistics."""
        return record(lab, manifest_id, grades)

    @server.tool(annotations=read)
    def export_experiment(
        manifest_id: ID, outcome_id: ID | None = None
    ) -> dict[str, object]:
        """Return a verified JSON plan, patch recipe and optional matched outcome record. Does not write a file."""
        return export(lab, manifest_id, outcome_id)
