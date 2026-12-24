"""Validated experiment requests, independent of the optional inference runtime."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .adapters import adapter
from .block_replay import ReplayPlan, check_block

Text = Annotated[str, Field(min_length=1, max_length=32768)]
Position = int | Literal["last", "closing_parenthesis"]
Component = Literal[
    "residual_stream", "attention", "routed_expert", "shared_expert", "recurrent_state"
]
Operation = Literal["replace", "suppress", "interpolate"]
Basis = Annotated[list[list[float]], Field(min_length=1, max_length=64)]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Site(Strict):
    block: int = Field(ge=0)
    component: Component = "residual_stream"
    position: Position = "last"
    donor_position: Position | None = None
    stream: int | None = Field(default=None, ge=0)
    intervention: Operation = "replace"
    strength: float | None = Field(default=None, ge=0, le=1)
    basis: Basis | None = None

    @model_validator(mode="after")
    def valid(self):
        if self.stream is not None and self.component != "residual_stream":
            raise ValueError("Only residual_stream selects a stream")
        if (self.intervention == "interpolate") != (self.strength is not None):
            raise ValueError("Specify strength exactly for interpolation")
        if self.basis is not None:
            size = len(self.basis[0])
            if (
                not size
                or len(self.basis) * size > 1_048_576
                or any(len(r) != size for r in self.basis)
            ):
                raise ValueError(
                    "Use a nonempty rectangular row basis of at most 1048576 elements"
                )
        return self


class Weight(Strict):
    block: int = Field(ge=0)
    tensor: str
    operation: Literal["scale", "set", "add"]
    value: float
    bounds: list[list[int]] | None = None

    def replay(self):
        return ReplayPlan.model_validate(self.model_dump())


class Example(Strict):
    prompt: Text
    donor: Text | None = None


class Common(Strict):
    persistent: bool = False
    seed: int = Field(default=42, ge=0, lt=2**31)
    pad_to: int | None = Field(default=None, ge=1, le=4096)
    interventions: list[Site] = Field(default_factory=list, max_length=32)
    weights: list[Weight] = Field(default_factory=list, max_length=8)

    def sites(self):
        return self.interventions

    def preflight(self, cp):
        backend, _, depth = adapter(cp)
        text = cp.config.get("text_config", cp.config)
        streams = text.get("hc_count", 4) if backend == "qwen4_stream" else 1
        for site in self.sites():
            check_block(site.block, depth)
            if site.stream is not None and site.stream >= streams:
                raise ValueError(f"Expected stream in [0, {streams})")
            if site.component == "recurrent_state":
                types = text.get("layer_types")
                if backend != "qwen4_stream" or (
                    types and types[site.block] != "linear_attention"
                ):
                    raise ValueError(
                        "Recurrent state requires a streamed Qwen4 linear-attention block"
                    )
        for edit in self.weights:
            edit.replay().preflight(cp)


class DecodePlan(Common):
    max_new_tokens: int = Field(default=32, ge=1, le=1024)
    batch_size: int = Field(default=1, ge=1, le=32)
    evaluation: Literal["full_generation", "next_token"] = "full_generation"

    @property
    def steps(self):
        return 1 if self.evaluation == "next_token" else self.max_new_tokens


class Pair(Strict):
    recipient: Text
    donor: Text


class PatchPlan(DecodePlan):
    operation: Literal["activation_patch_replay"] = "activation_patch_replay"
    recipient: Text | None = None
    donor: Text | None = None
    dataset: list[Pair] | None = Field(default=None, min_length=1, max_length=4096)
    block: int | None = Field(default=None, ge=0)
    component: Component | None = None
    position: Position | None = None
    donor_position: Position | None = None
    stream: int | None = Field(default=None, ge=0)
    intervention: Operation | None = None
    strength: float | None = None
    basis: Basis | None = None
    controls: list[Literal["identity", "random_norm", "reverse"]] = Field(
        default_factory=lambda: ["identity", "random_norm", "reverse"], max_length=3
    )

    def sites(self):
        fields = {
            k: getattr(self, k)
            for k in Site.model_fields
            if getattr(self, k) is not None
        }
        if self.interventions:
            if fields:
                raise ValueError("Choose one top-level site or a list of interventions")
            return self.interventions
        return [Site.model_validate(fields)]

    def examples(self):
        pairs = self.dataset or [Pair(recipient=self.recipient, donor=self.donor)]
        return [Example(prompt=p.recipient, donor=p.donor) for p in pairs]

    @model_validator(mode="after")
    def validate_patch(self):
        if self.dataset is None:
            if not self.recipient or not self.donor:
                raise ValueError("Supply recipient and donor or a paired dataset")
        elif self.recipient is not None or self.donor is not None:
            raise ValueError("Use only the dataset for multiple prompt pairs")
        if len(set(self.controls)) != len(self.controls):
            raise ValueError("Duplicate control")
        if self.weights:
            raise ValueError(
                "Use generate_with_interventions to combine weight and activation edits"
            )
        self.sites()
        return self


class GenerationPlan(DecodePlan):
    operation: Literal["generate_with_interventions"] = "generate_with_interventions"
    prompt: Text | None = None
    donor: Text | None = None
    prompts: list[Text] | None = Field(default=None, min_length=1, max_length=4096)
    dataset: list[Example] | None = Field(default=None, min_length=1, max_length=4096)

    def examples(self):
        if self.dataset:
            return self.dataset
        return [
            Example(prompt=p, donor=self.donor) for p in self.prompts or [self.prompt]
        ]

    @model_validator(mode="after")
    def validate_generation(self):
        if sum(
            v is not None for v in (self.prompt, self.prompts, self.dataset)
        ) != 1 or (self.dataset and self.donor):
            raise ValueError("Choose prompt, prompts or a dataset with per-row donors")
        if any(s.intervention != "suppress" for s in self.sites()) and any(
            not r.donor for r in self.examples()
        ):
            raise ValueError(
                "Replacement and interpolation need a donor for every example"
            )
        return self


class InvariancePlan(Common):
    operation: Literal["execution_invariance_test"] = "execution_invariance_test"
    prompt: Text
    neighbor: Text
    suffix: Text
    donor: Text | None = None
    atol: float = Field(default=0, ge=0, le=1)
    rtol: float = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def valid(self):
        if self.weights:
            raise ValueError("Use activation sites for single-row isolation")
        if any(s.intervention != "suppress" for s in self.sites()) and not self.donor:
            raise ValueError("Supply donor for replacement or interpolation")
        return self


PLANS = {
    "activation_patch_replay": PatchPlan,
    "generate_with_interventions": GenerationPlan,
    "execution_invariance_test": InvariancePlan,
}
