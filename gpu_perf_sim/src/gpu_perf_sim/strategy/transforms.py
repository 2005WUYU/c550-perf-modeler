"""Target-independent capability-restricted local algebraic rewrite rules and certificate verifier."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple, Union

from gpu_perf_sim.spec import DType, NumericalContract

SiteKind = Literal[
    "producer_consumer_edge",
    "bilinear_reduction",
    "reduction",
    "intermediate_value",
    "recurrence_scc",
    "bit_decode_edge",
]

VALID_SITE_KINDS: Tuple[str, ...] = (
    "producer_consumer_edge",
    "bilinear_reduction",
    "reduction",
    "intermediate_value",
    "recurrence_scc",
    "bit_decode_edge",
)

ASSOCIATIVE_COMBINE_OPS: Tuple[str, ...] = (
    "sum",
    "max",
    "min",
    "prod",
    "and",
    "or",
    "xor",
)


def _check_non_empty_str(val: Any, label: str) -> str:
    if not isinstance(val, str) or not val:
        raise ValueError(f"{label} must be a non-empty string, got {val!r}")
    return val


def _check_nonneg_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {val!r}")
    return val


def _freeze_mapping(raw: Optional[Mapping[str, Any]], label: str) -> Mapping[str, Any]:
    if raw is None:
        return MappingProxyType({})
    if not isinstance(raw, Mapping):
        raise TypeError(f"{label} must be a Mapping, got {type(raw).__name__}")
    return MappingProxyType({str(k): v for k, v in raw.items()})


@dataclass(frozen=True, order=True)
class SiteId:
    """Immutable structural identity of a local algebraic rewrite site."""

    statement_index: int
    expression_path: Tuple[str, ...]
    binder_id: str
    result_port: str

    def __post_init__(self) -> None:
        _check_nonneg_int(self.statement_index, "SiteId.statement_index")
        norm_path = tuple(
            _check_non_empty_str(str(seg), "SiteId.expression_path item")
            for seg in self.expression_path
        )
        object.__setattr__(self, "expression_path", norm_path)
        _check_non_empty_str(self.binder_id, "SiteId.binder_id")
        _check_non_empty_str(self.result_port, "SiteId.result_port")

    @property
    def local_projection_key(self) -> Tuple[Tuple[str, ...], str, str]:
        """Region-relative structural projection invariant to outer statement offset."""
        return (self.expression_path, self.binder_id, self.result_port)

    def to_key(self) -> str:
        path_str = "/".join(self.expression_path) if self.expression_path else "."
        return f"site:s{self.statement_index}:{path_str}:{self.binder_id}->{self.result_port}"

    def __str__(self) -> str:
        return self.to_key()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "statement_index": self.statement_index,
            "expression_path": list(self.expression_path),
            "binder_id": self.binder_id,
            "result_port": self.result_port,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SiteId":
        return cls(
            statement_index=int(data["statement_index"]),
            expression_path=tuple(str(x) for x in data.get("expression_path", ())),
            binder_id=str(data["binder_id"]),
            result_port=str(data["result_port"]),
        )


SiteIdentifier = Union[SiteId, str]


def _check_site_identifier(val: Any, label: str) -> SiteIdentifier:
    if isinstance(val, SiteId):
        return val
    if isinstance(val, str) and val:
        return val
    raise ValueError(f"{label} must be a SiteId or non-empty string, got {val!r}")


@dataclass(frozen=True)
class ValuePort:
    """Capability-restricted port summary for an input or output value at a local site."""

    port_id: str
    dtype: DType
    shape_axes: Tuple[str, ...]
    is_live_output: bool = False
    consumer_count: int = 1
    has_alias_conflict: bool = False

    def __post_init__(self) -> None:
        _check_non_empty_str(self.port_id, "ValuePort.port_id")
        if not isinstance(self.dtype, DType):
            raise TypeError(f"ValuePort.dtype must be DType, got {type(self.dtype).__name__}")
        norm_axes = tuple(_check_non_empty_str(a, "ValuePort.shape_axes item") for a in self.shape_axes)
        object.__setattr__(self, "shape_axes", norm_axes)
        if not isinstance(self.is_live_output, bool):
            raise TypeError("ValuePort.is_live_output must be bool")
        _check_nonneg_int(self.consumer_count, "ValuePort.consumer_count")
        if not isinstance(self.has_alias_conflict, bool):
            raise TypeError("ValuePort.has_alias_conflict must be bool")


@dataclass(frozen=True)
class LocalFacts:
    """Target-independent local algebraic and domain properties at a rewrite site."""

    domain_axes: Tuple[str, ...]
    reduction_axes: Tuple[str, ...] = ()
    active_points: int = 0
    is_bilinear_reduction: bool = False
    combine_op: Optional[str] = None
    has_dependence_cycle: bool = False
    producer_domain_compatible: bool = False
    consumer_preserves_materialization: bool = True
    has_aliasing_update: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        norm_dom = tuple(_check_non_empty_str(a, "LocalFacts.domain_axes item") for a in self.domain_axes)
        norm_red = tuple(_check_non_empty_str(a, "LocalFacts.reduction_axes item") for a in self.reduction_axes)
        object.__setattr__(self, "domain_axes", norm_dom)
        object.__setattr__(self, "reduction_axes", norm_red)
        _check_nonneg_int(self.active_points, "LocalFacts.active_points")
        for bname in (
            "is_bilinear_reduction",
            "has_dependence_cycle",
            "producer_domain_compatible",
            "consumer_preserves_materialization",
            "has_aliasing_update",
        ):
            if not isinstance(getattr(self, bname), bool):
                raise TypeError(f"LocalFacts.{bname} must be bool")
        if self.combine_op is not None:
            _check_non_empty_str(self.combine_op, "LocalFacts.combine_op")
        object.__setattr__(self, "extra", _freeze_mapping(self.extra, "LocalFacts.extra"))


@dataclass(frozen=True)
class RewriteSite:
    """Capability-restricted local rewrite window decoupled from whole-graph and target details."""

    site_id: SiteIdentifier
    site_kind: SiteKind
    root: Any
    inputs: Tuple[ValuePort, ...]
    outputs: Tuple[ValuePort, ...]
    facts: LocalFacts
    numerics: NumericalContract

    def __post_init__(self) -> None:
        _check_site_identifier(self.site_id, "RewriteSite.site_id")
        if self.site_kind not in VALID_SITE_KINDS:
            raise ValueError(
                f"RewriteSite.site_kind must be in {VALID_SITE_KINDS}, got {self.site_kind!r}"
            )
        norm_in = tuple(self.inputs)
        norm_out = tuple(self.outputs)
        if not all(isinstance(p, ValuePort) for p in norm_in):
            raise TypeError("RewriteSite.inputs must contain ValuePort instances")
        if not all(isinstance(p, ValuePort) for p in norm_out):
            raise TypeError("RewriteSite.outputs must contain ValuePort instances")
        object.__setattr__(self, "inputs", norm_in)
        object.__setattr__(self, "outputs", norm_out)
        if not isinstance(self.facts, LocalFacts):
            raise TypeError("RewriteSite.facts must be LocalFacts")
        if not isinstance(self.numerics, NumericalContract):
            raise TypeError("RewriteSite.numerics must be NumericalContract")


@dataclass(frozen=True)
class AlgebraicCertificate:
    """Auditable proof record listing mathematical premises and postcondition obligations."""

    rule_id: str
    law_name: str
    premises: Tuple[str, ...]
    obligations: Tuple[str, ...]
    requires_associativity: bool = False
    requires_split_reduction: bool = False
    preserves_original_alternative: bool = True
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_non_empty_str(self.rule_id, "AlgebraicCertificate.rule_id")
        _check_non_empty_str(self.law_name, "AlgebraicCertificate.law_name")
        norm_prem = tuple(_check_non_empty_str(p, "AlgebraicCertificate.premises item") for p in self.premises)
        norm_obl = tuple(_check_non_empty_str(o, "AlgebraicCertificate.obligations item") for o in self.obligations)
        object.__setattr__(self, "premises", norm_prem)
        object.__setattr__(self, "obligations", norm_obl)
        for bname in (
            "requires_associativity",
            "requires_split_reduction",
            "preserves_original_alternative",
        ):
            if not isinstance(getattr(self, bname), bool):
                raise TypeError(f"AlgebraicCertificate.{bname} must be bool")
        object.__setattr__(
            self,
            "parameters",
            _freeze_mapping(self.parameters, "AlgebraicCertificate.parameters"),
        )


@dataclass(frozen=True)
class Rewrite:
    """Certified local algebraic transformation candidate at a single RewriteSite."""

    rule_id: str
    site_id: SiteIdentifier
    replacement_kind: str
    parameters: Mapping[str, Any]
    port_mapping: Mapping[str, str]
    proof: AlgebraicCertificate
    preserves_materialized_output: bool = False

    def __post_init__(self) -> None:
        _check_non_empty_str(self.rule_id, "Rewrite.rule_id")
        _check_site_identifier(self.site_id, "Rewrite.site_id")
        _check_non_empty_str(self.replacement_kind, "Rewrite.replacement_kind")
        if not isinstance(self.proof, AlgebraicCertificate):
            raise TypeError("Rewrite.proof must be AlgebraicCertificate")
        if not isinstance(self.preserves_materialized_output, bool):
            raise TypeError("Rewrite.preserves_materialized_output must be bool")
        object.__setattr__(self, "parameters", _freeze_mapping(self.parameters, "Rewrite.parameters"))
        if not isinstance(self.port_mapping, Mapping):
            raise TypeError("Rewrite.port_mapping must be a Mapping")
        clean_pm = {
            _check_non_empty_str(str(k), "port_mapping key"): _check_non_empty_str(str(v), "port_mapping value")
            for k, v in self.port_mapping.items()
        }
        object.__setattr__(self, "port_mapping", MappingProxyType(clean_pm))


LocalRuleFn = Callable[[RewriteSite], Tuple[Rewrite, ...]]
LocalVerifierFn = Callable[[RewriteSite, Rewrite], Tuple[bool, Tuple[str, ...]]]

_LOCAL_RULE_REGISTRY: Dict[str, LocalRuleFn] = {}
_LOCAL_VERIFIER_REGISTRY: Dict[str, LocalVerifierFn] = {}
_LOCAL_ALLOWED_REPLACEMENTS: Dict[str, Tuple[str, ...]] = {
    "identity_baseline": ("preserve_original",),
}


def _default_port_mapping(site: RewriteSite) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for p in site.inputs:
        mapping[p.port_id] = p.port_id
    for p in site.outputs:
        mapping[p.port_id] = p.port_id
    return mapping


def make_identity_rewrite(site: RewriteSite) -> Rewrite:
    """Construct the explicit identity baseline alternative so original evaluation is always preserved."""
    cert = AlgebraicCertificate(
        rule_id="identity_baseline",
        law_name="reflexive_semantic_equivalence",
        premises=("well_formed_local_site",),
        obligations=("preserve_exact_semantics",),
        requires_associativity=False,
        requires_split_reduction=False,
        preserves_original_alternative=True,
    )
    return Rewrite(
        rule_id="identity_baseline",
        site_id=site.site_id,
        replacement_kind="preserve_original",
        parameters={},
        port_mapping=_default_port_mapping(site),
        proof=cert,
        preserves_materialized_output=True,
    )


def register_local_rule(
    rule_id: str,
    fn: LocalRuleFn,
    *,
    verifier: Optional[LocalVerifierFn] = None,
    allowed_replacement_kinds: Optional[Sequence[str]] = None,
) -> None:
    """Register a target-independent local algebraic rule with an independent verifier."""
    _check_non_empty_str(rule_id, "rule_id")
    if rule_id == "identity_baseline" or rule_id in _LOCAL_RULE_REGISTRY or rule_id in _LOCAL_VERIFIER_REGISTRY:
        raise ValueError(f"Duplicate local rule registration for rule_id={rule_id!r}")
    if not callable(fn):
        raise TypeError("Local rule function must be callable")
    if verifier is None:
        raise ValueError(f"Local rule {rule_id!r} requires a non-None independent verifier callable")
    if not callable(verifier):
        raise TypeError("Local rule verifier must be callable")
    norm_kinds: Optional[Tuple[str, ...]] = None
    if allowed_replacement_kinds is not None:
        norm_kinds = tuple(
            _check_non_empty_str(str(k), "allowed_replacement_kinds item")
            for k in allowed_replacement_kinds
        )
        if not norm_kinds:
            raise ValueError("allowed_replacement_kinds cannot be empty when provided")
    _LOCAL_RULE_REGISTRY[rule_id] = fn
    _LOCAL_VERIFIER_REGISTRY[rule_id] = verifier
    if norm_kinds is not None:
        _LOCAL_ALLOWED_REPLACEMENTS[rule_id] = norm_kinds


def registered_local_rule_ids() -> Tuple[str, ...]:
    """Return registered local algebraic rule identifiers in deterministic registration order."""
    return tuple(_LOCAL_RULE_REGISTRY.keys())


def _verify_port_mapping_against_site(
    site: RewriteSite,
    rewrite: Rewrite,
    *,
    require_identity_names: bool = False,
) -> List[str]:
    reasons: List[str] = []
    if not rewrite.port_mapping:
        reasons.append("Rewrite.port_mapping must be non-empty")
        return reasons

    in_ids = [p.port_id for p in site.inputs]
    out_ids = [p.port_id for p in site.outputs]
    valid_ports: Set[str] = set(in_ids) | set(out_ids)

    for out_id in out_ids:
        if out_id not in rewrite.port_mapping:
            reasons.append(f"Required output port {out_id!r} is missing from Rewrite.port_mapping")
    for in_id in in_ids:
        if in_id not in rewrite.port_mapping:
            reasons.append(f"Required input port {in_id!r} is missing from Rewrite.port_mapping")

    unknown_keys = sorted(set(rewrite.port_mapping.keys()) - valid_ports)
    if unknown_keys:
        reasons.append(
            f"Rewrite.port_mapping contains bogus unreferenced port keys {unknown_keys}"
        )

    distinct_out_ids = list(dict.fromkeys(out_ids))
    mapped_outputs = [
        rewrite.port_mapping[oid] for oid in distinct_out_ids if oid in rewrite.port_mapping
    ]
    if len(set(mapped_outputs)) != len(mapped_outputs):
        reasons.append(
            f"Rewrite.port_mapping collapses distinct output ports onto colliding targets: {dict(rewrite.port_mapping)}"
        )

    if require_identity_names:
        for pid in valid_ports:
            if pid in rewrite.port_mapping and rewrite.port_mapping[pid] != pid:
                reasons.append(
                    f"Rule {rewrite.rule_id!r} requires preserving port identifier {pid!r}, "
                    f"got mapped port {rewrite.port_mapping[pid]!r}"
                )

    return reasons


def _rule_producer_consumer_fusion(site: RewriteSite) -> Tuple[Rewrite, ...]:
    if site.site_kind != "producer_consumer_edge":
        return ()
    facts = site.facts
    if not facts.producer_domain_compatible:
        return ()
    if facts.has_dependence_cycle or facts.has_aliasing_update:
        return ()
    if any(p.has_alias_conflict for p in site.inputs) or any(p.has_alias_conflict for p in site.outputs):
        return ()

    must_preserve_materialized = any(
        p.is_live_output or p.consumer_count > 1 for p in site.outputs
    )
    obligations: List[str] = ["preserve_pointwise_or_tile_value_equivalence"]
    if must_preserve_materialized:
        obligations.append("dual_write_or_preserve_shared_producer_output")
    else:
        obligations.append("inline_single_consumer_producer")

    cert = AlgebraicCertificate(
        rule_id="producer_consumer_fusion",
        law_name="substitution_and_domain_pullback",
        premises=(
            "producer_consumer_edge_site",
            "producer_domain_compatible",
            "acyclic_dependence",
            "no_aliasing_update",
        ),
        obligations=tuple(obligations),
        requires_associativity=False,
        requires_split_reduction=False,
        preserves_original_alternative=True,
        parameters={"must_preserve_materialized": must_preserve_materialized},
    )
    rw = Rewrite(
        rule_id="producer_consumer_fusion",
        site_id=site.site_id,
        replacement_kind=(
            "fuse_with_preserved_producer_write"
            if must_preserve_materialized
            else "fuse_inline_producer_consumer"
        ),
        parameters={"dual_write": must_preserve_materialized},
        port_mapping=_default_port_mapping(site),
        proof=cert,
        preserves_materialized_output=must_preserve_materialized,
    )
    return (rw,)


def _verify_producer_consumer_fusion(
    site: RewriteSite,
    rewrite: Rewrite,
) -> Tuple[bool, Tuple[str, ...]]:
    reasons: List[str] = []
    if site.site_kind != "producer_consumer_edge":
        reasons.append(
            f"producer_consumer_fusion requires site_kind=='producer_consumer_edge', got {site.site_kind!r}"
        )
    if not site.facts.producer_domain_compatible:
        reasons.append("producer_consumer_fusion requires facts.producer_domain_compatible==True")
    if site.facts.has_dependence_cycle:
        reasons.append("producer_consumer_fusion forbidden when facts.has_dependence_cycle==True")
    if site.facts.has_aliasing_update:
        reasons.append("producer_consumer_fusion forbidden when facts.has_aliasing_update==True")
    if any(p.has_alias_conflict for p in site.inputs) or any(p.has_alias_conflict for p in site.outputs):
        reasons.append("producer_consumer_fusion forbidden when any port has_alias_conflict==True")

    must_preserve = any(p.is_live_output or p.consumer_count > 1 for p in site.outputs)
    expected_kind = (
        "fuse_with_preserved_producer_write"
        if must_preserve
        else "fuse_inline_producer_consumer"
    )
    if rewrite.replacement_kind != expected_kind:
        reasons.append(
            f"producer_consumer_fusion requires replacement_kind=={expected_kind!r}, "
            f"got {rewrite.replacement_kind!r}"
        )
    if must_preserve and not rewrite.preserves_materialized_output:
        reasons.append(
            "producer_consumer_fusion must set preserves_materialized_output=True for live or multi-consumer output"
        )
    if not must_preserve and rewrite.preserves_materialized_output:
        reasons.append(
            "producer_consumer_fusion inline replacement must set preserves_materialized_output=False"
        )

    req_premises = {
        "producer_consumer_edge_site",
        "producer_domain_compatible",
        "acyclic_dependence",
        "no_aliasing_update",
    }
    missing_prem = sorted(req_premises - set(rewrite.proof.premises))
    if missing_prem:
        reasons.append(f"producer_consumer_fusion missing required premises {missing_prem}")

    req_obl = {
        "preserve_pointwise_or_tile_value_equivalence",
        (
            "dual_write_or_preserve_shared_producer_output"
            if must_preserve
            else "inline_single_consumer_producer"
        ),
    }
    missing_obl = sorted(req_obl - set(rewrite.proof.obligations))
    if missing_obl:
        reasons.append(f"producer_consumer_fusion missing required obligations {missing_obl}")

    reasons.extend(_verify_port_mapping_against_site(site, rewrite, require_identity_names=True))
    return (len(reasons) == 0), tuple(reasons)


def _rule_bilinear_reduction_tiling(site: RewriteSite) -> Tuple[Rewrite, ...]:
    if site.site_kind != "bilinear_reduction":
        return ()
    facts = site.facts
    if not facts.is_bilinear_reduction or not facts.reduction_axes:
        return ()
    if facts.has_dependence_cycle:
        return ()
    if facts.combine_op is not None and facts.combine_op != "sum":
        return ()

    cert = AlgebraicCertificate(
        rule_id="bilinear_reduction_tiling",
        law_name="semiring_distributivity_and_domain_partition",
        premises=(
            "bilinear_reduction_site",
            "is_bilinear_reduction",
            "non_empty_reduction_axes",
            "acyclic_dependence",
        ),
        obligations=(
            "preserve_bilinear_term_multiplicity",
            "cover_complete_output_domain",
        ),
        requires_associativity=False,
        requires_split_reduction=False,
        preserves_original_alternative=True,
        parameters={
            "domain_axes": facts.domain_axes,
            "reduction_axes": facts.reduction_axes,
        },
    )
    rw = Rewrite(
        rule_id="bilinear_reduction_tiling",
        site_id=site.site_id,
        replacement_kind="tiled_bilinear_accumulate",
        parameters={"reduction_axes": facts.reduction_axes},
        port_mapping=_default_port_mapping(site),
        proof=cert,
        preserves_materialized_output=any(p.is_live_output for p in site.outputs),
    )
    return (rw,)


def _verify_bilinear_reduction_tiling(
    site: RewriteSite,
    rewrite: Rewrite,
) -> Tuple[bool, Tuple[str, ...]]:
    reasons: List[str] = []
    if site.site_kind != "bilinear_reduction":
        reasons.append(
            f"bilinear_reduction_tiling requires site_kind=='bilinear_reduction', got {site.site_kind!r}"
        )
    if not site.facts.is_bilinear_reduction:
        reasons.append("bilinear_reduction_tiling requires facts.is_bilinear_reduction==True")
    if not site.facts.reduction_axes:
        reasons.append("bilinear_reduction_tiling requires non-empty facts.reduction_axes")
    if site.facts.has_dependence_cycle:
        reasons.append("bilinear_reduction_tiling forbidden on cyclic dependence site")
    if site.facts.combine_op is not None and site.facts.combine_op != "sum":
        reasons.append(
            f"bilinear_reduction_tiling requires sum combine_op, got {site.facts.combine_op!r}"
        )

    if rewrite.replacement_kind != "tiled_bilinear_accumulate":
        reasons.append(
            "bilinear_reduction_tiling requires replacement_kind=='tiled_bilinear_accumulate', "
            f"got {rewrite.replacement_kind!r}"
        )
    param_red = rewrite.parameters.get("reduction_axes")
    if not isinstance(param_red, (tuple, list)) or tuple(param_red) != site.facts.reduction_axes:
        reasons.append(
            f"bilinear_reduction_tiling parameters['reduction_axes'] ({param_red!r}) "
            f"must match site.facts.reduction_axes ({site.facts.reduction_axes!r})"
        )
    has_live_out = any(p.is_live_output for p in site.outputs)
    if has_live_out and not rewrite.preserves_materialized_output:
        reasons.append(
            "bilinear_reduction_tiling must set preserves_materialized_output=True when output port is live"
        )

    req_premises = {
        "bilinear_reduction_site",
        "is_bilinear_reduction",
        "non_empty_reduction_axes",
        "acyclic_dependence",
    }
    missing_prem = sorted(req_premises - set(rewrite.proof.premises))
    if missing_prem:
        reasons.append(f"bilinear_reduction_tiling missing required premises {missing_prem}")

    req_obl = {
        "preserve_bilinear_term_multiplicity",
        "cover_complete_output_domain",
    }
    missing_obl = sorted(req_obl - set(rewrite.proof.obligations))
    if missing_obl:
        reasons.append(f"bilinear_reduction_tiling missing required obligations {missing_obl}")

    reasons.extend(_verify_port_mapping_against_site(site, rewrite, require_identity_names=True))
    return (len(reasons) == 0), tuple(reasons)


def _check_reassociation_premises(site: RewriteSite) -> List[str]:
    reasons: List[str] = []
    if site.site_kind not in {"bilinear_reduction", "reduction"}:
        reasons.append(
            f"reduction_reassociation requires site_kind in {{'bilinear_reduction', 'reduction'}}, "
            f"got {site.site_kind!r}"
        )
    if not site.facts.reduction_axes:
        reasons.append("reduction_reassociation requires non-empty facts.reduction_axes")
    if site.facts.has_dependence_cycle:
        reasons.append("reduction_reassociation forbidden when facts.has_dependence_cycle==True")
    if bool(site.facts.extra.get("fixed_order", False)):
        reasons.append("reduction_reassociation forbidden on fixed-order fold")
    if site.facts.combine_op not in ASSOCIATIVE_COMBINE_OPS:
        reasons.append(
            f"reduction_reassociation requires combine_op in {ASSOCIATIVE_COMBINE_OPS}, "
            f"got {site.facts.combine_op!r}"
        )

    acc_pol = site.numerics.accumulation
    if not acc_pol.allow_split_reduction:
        reasons.append("reduction_reassociation requires numerics.accumulation.allow_split_reduction==True")
    if not acc_pol.allow_reassociation:
        reasons.append("reduction_reassociation requires numerics.accumulation.allow_reassociation==True")
    if acc_pol.require_deterministic_reduction:
        reasons.append(
            "reduction_reassociation forbidden when numerics.accumulation.require_deterministic_reduction==True"
        )
    if acc_pol.require_bitwise_determinism:
        reasons.append(
            "reduction_reassociation forbidden when numerics.accumulation.require_bitwise_determinism==True"
        )
    return reasons


def _rule_reduction_reassociation(site: RewriteSite) -> Tuple[Rewrite, ...]:
    if _check_reassociation_premises(site):
        return ()

    assert site.facts.combine_op is not None
    cert = AlgebraicCertificate(
        rule_id="reduction_reassociation",
        law_name="associative_monoid_tree_and_split_decomposition",
        premises=(
            "associative_combine_operator",
            "non_empty_reduction_axes",
            "allow_reassociation",
            "allow_split_reduction",
            "no_deterministic_reduction_requirement",
            "no_bitwise_determinism_requirement",
        ),
        obligations=(
            "complete_partial_reduction_merge",
            "initialize_empty_partitions_with_monoid_identity",
        ),
        requires_associativity=True,
        requires_split_reduction=True,
        preserves_original_alternative=True,
        parameters={
            "combine_op": site.facts.combine_op,
            "reduction_axes": site.facts.reduction_axes,
        },
    )
    rw = Rewrite(
        rule_id="reduction_reassociation",
        site_id=site.site_id,
        replacement_kind="split_and_tree_reduce",
        parameters={
            "combine_op": site.facts.combine_op,
            "reduction_axes": site.facts.reduction_axes,
        },
        port_mapping=_default_port_mapping(site),
        proof=cert,
        preserves_materialized_output=any(p.is_live_output for p in site.outputs),
    )
    return (rw,)


def _verify_reduction_reassociation(
    site: RewriteSite,
    rewrite: Rewrite,
) -> Tuple[bool, Tuple[str, ...]]:
    reasons = _check_reassociation_premises(site)
    if rewrite.replacement_kind != "split_and_tree_reduce":
        reasons.append(
            "reduction_reassociation requires replacement_kind=='split_and_tree_reduce', "
            f"got {rewrite.replacement_kind!r}"
        )
    if not rewrite.proof.requires_associativity:
        reasons.append("reduction_reassociation certificate must set requires_associativity=True")
    if not rewrite.proof.requires_split_reduction:
        reasons.append("reduction_reassociation certificate must set requires_split_reduction=True")
    if rewrite.parameters.get("combine_op") != site.facts.combine_op:
        reasons.append(
            f"reduction_reassociation parameters['combine_op'] ({rewrite.parameters.get('combine_op')!r}) "
            f"must match site.facts.combine_op ({site.facts.combine_op!r})"
        )
    param_red = rewrite.parameters.get("reduction_axes")
    if not isinstance(param_red, (tuple, list)) or tuple(param_red) != site.facts.reduction_axes:
        reasons.append(
            f"reduction_reassociation parameters['reduction_axes'] ({param_red!r}) "
            f"must match site.facts.reduction_axes ({site.facts.reduction_axes!r})"
        )
    has_live_out = any(p.is_live_output for p in site.outputs)
    if has_live_out and not rewrite.preserves_materialized_output:
        reasons.append(
            "reduction_reassociation must set preserves_materialized_output=True when output port is live"
        )

    req_premises = {
        "associative_combine_operator",
        "non_empty_reduction_axes",
        "allow_reassociation",
        "allow_split_reduction",
        "no_deterministic_reduction_requirement",
        "no_bitwise_determinism_requirement",
    }
    missing_prem = sorted(req_premises - set(rewrite.proof.premises))
    if missing_prem:
        reasons.append(f"reduction_reassociation missing required premises {missing_prem}")

    req_obl = {
        "complete_partial_reduction_merge",
        "initialize_empty_partitions_with_monoid_identity",
    }
    missing_obl = sorted(req_obl - set(rewrite.proof.obligations))
    if missing_obl:
        reasons.append(f"reduction_reassociation missing required obligations {missing_obl}")

    reasons.extend(_verify_port_mapping_against_site(site, rewrite, require_identity_names=True))
    return (len(reasons) == 0), tuple(reasons)


def _check_intermediate_elimination_premises(site: RewriteSite) -> List[str]:
    reasons: List[str] = []
    if site.site_kind != "intermediate_value":
        reasons.append(
            f"intermediate_elimination requires site_kind=='intermediate_value', got {site.site_kind!r}"
        )
    if not site.outputs:
        reasons.append("intermediate_elimination requires at least one output port")
    for p in site.outputs:
        if p.is_live_output:
            reasons.append(
                f"intermediate_elimination forbidden on live output port {p.port_id!r}"
            )
        if p.consumer_count != 1:
            reasons.append(
                f"intermediate_elimination requires consumer_count==1 on port {p.port_id!r}, "
                f"got {p.consumer_count}"
            )
        if p.has_alias_conflict:
            reasons.append(
                f"intermediate_elimination forbidden on aliased port {p.port_id!r}"
            )
    if site.facts.has_aliasing_update:
        reasons.append("intermediate_elimination forbidden when facts.has_aliasing_update==True")
    if site.facts.has_dependence_cycle:
        reasons.append("intermediate_elimination forbidden when facts.has_dependence_cycle==True")
    if not site.facts.producer_domain_compatible:
        reasons.append("intermediate_elimination requires facts.producer_domain_compatible==True")
    return reasons


def _rule_intermediate_elimination(site: RewriteSite) -> Tuple[Rewrite, ...]:
    if _check_intermediate_elimination_premises(site):
        return ()

    cert = AlgebraicCertificate(
        rule_id="intermediate_elimination",
        law_name="dead_store_and_ephemeral_buffer_elision",
        premises=(
            "intermediate_value_site",
            "non_live_single_consumer_outputs",
            "producer_domain_compatible",
            "no_aliasing_update",
            "acyclic_dependence",
        ),
        obligations=("evaluate_inline_at_unique_consumer",),
        requires_associativity=False,
        requires_split_reduction=False,
        preserves_original_alternative=True,
    )
    rw = Rewrite(
        rule_id="intermediate_elimination",
        site_id=site.site_id,
        replacement_kind="elide_intermediate_materialization",
        parameters={},
        port_mapping=_default_port_mapping(site),
        proof=cert,
        preserves_materialized_output=False,
    )
    return (rw,)


def _verify_intermediate_elimination(
    site: RewriteSite,
    rewrite: Rewrite,
) -> Tuple[bool, Tuple[str, ...]]:
    reasons = _check_intermediate_elimination_premises(site)
    if rewrite.replacement_kind != "elide_intermediate_materialization":
        reasons.append(
            "intermediate_elimination requires replacement_kind=='elide_intermediate_materialization', "
            f"got {rewrite.replacement_kind!r}"
        )
    if rewrite.preserves_materialized_output:
        reasons.append(
            "intermediate_elimination rewrite must have preserves_materialized_output==False"
        )

    req_premises = {
        "intermediate_value_site",
        "non_live_single_consumer_outputs",
        "producer_domain_compatible",
        "no_aliasing_update",
        "acyclic_dependence",
    }
    missing_prem = sorted(req_premises - set(rewrite.proof.premises))
    if missing_prem:
        reasons.append(f"intermediate_elimination missing required premises {missing_prem}")

    if "evaluate_inline_at_unique_consumer" not in rewrite.proof.obligations:
        reasons.append(
            "intermediate_elimination missing required obligation 'evaluate_inline_at_unique_consumer'"
        )

    reasons.extend(_verify_port_mapping_against_site(site, rewrite, require_identity_names=True))
    return (len(reasons) == 0), tuple(reasons)


def _verify_identity_baseline(
    site: RewriteSite,
    rewrite: Rewrite,
) -> Tuple[bool, Tuple[str, ...]]:
    reasons: List[str] = []
    if rewrite.replacement_kind != "preserve_original":
        reasons.append(
            f"identity_baseline requires replacement_kind=='preserve_original', got {rewrite.replacement_kind!r}"
        )
    if not rewrite.preserves_materialized_output:
        reasons.append("identity_baseline must set preserves_materialized_output=True")
    if "well_formed_local_site" not in rewrite.proof.premises:
        reasons.append("identity_baseline missing required premise 'well_formed_local_site'")
    if "preserve_exact_semantics" not in rewrite.proof.obligations:
        reasons.append("identity_baseline missing required obligation 'preserve_exact_semantics'")
    reasons.extend(_verify_port_mapping_against_site(site, rewrite, require_identity_names=True))
    return (len(reasons) == 0), tuple(reasons)


def verify_rewrite_certificate(
    site: RewriteSite,
    rewrite: Rewrite,
) -> Tuple[bool, Tuple[str, ...]]:
    """Independently re-verify every structural, port-liveness, and numerical premise of a Rewrite."""
    if not isinstance(site, RewriteSite):
        raise TypeError("site must be a RewriteSite")
    if not isinstance(rewrite, Rewrite):
        raise TypeError("rewrite must be a Rewrite")

    reasons: List[str] = []
    if type(rewrite.site_id) is not type(site.site_id) or rewrite.site_id != site.site_id:
        reasons.append(
            f"Rewrite.site_id ({rewrite.site_id!r}) does not match RewriteSite.site_id ({site.site_id!r})"
        )
    if rewrite.rule_id != rewrite.proof.rule_id:
        reasons.append(
            f"Rewrite.rule_id ({rewrite.rule_id!r}) does not match proof.rule_id ({rewrite.proof.rule_id!r})"
        )
    if not rewrite.proof.preserves_original_alternative:
        reasons.append("AlgebraicCertificate.preserves_original_alternative must be True")
    if not rewrite.proof.premises:
        reasons.append("AlgebraicCertificate.premises must be non-empty")
    if not rewrite.proof.obligations:
        reasons.append("AlgebraicCertificate.obligations must be non-empty")

    reasons.extend(_verify_port_mapping_against_site(site, rewrite, require_identity_names=False))

    allowed_kinds = _LOCAL_ALLOWED_REPLACEMENTS.get(rewrite.rule_id)
    if allowed_kinds is not None and rewrite.replacement_kind not in allowed_kinds:
        reasons.append(
            f"Rule {rewrite.rule_id!r} forbids replacement_kind={rewrite.replacement_kind!r}; "
            f"allowed={allowed_kinds}"
        )

    acc_pol = site.numerics.accumulation
    if rewrite.proof.requires_associativity:
        if not acc_pol.allow_reassociation:
            reasons.append("Certificate requires associativity, but allow_reassociation is False")
        if acc_pol.require_bitwise_determinism:
            reasons.append("Certificate requires associativity, but require_bitwise_determinism is True")
        if site.facts.combine_op is not None and site.facts.combine_op not in ASSOCIATIVE_COMBINE_OPS:
            reasons.append(
                f"Certificate requires associativity, but combine_op={site.facts.combine_op!r} is non-associative"
            )

    if rewrite.proof.requires_split_reduction:
        if not acc_pol.allow_split_reduction:
            reasons.append("Certificate requires split reduction, but allow_split_reduction is False")
        if acc_pol.require_deterministic_reduction:
            reasons.append(
                "Certificate requires split reduction, but require_deterministic_reduction is True"
            )
        if acc_pol.require_bitwise_determinism:
            reasons.append(
                "Certificate requires split reduction, but require_bitwise_determinism is True"
            )

    if rewrite.rule_id == "identity_baseline":
        ok_rule, rule_reasons = _verify_identity_baseline(site, rewrite)
        if not ok_rule:
            for r in rule_reasons:
                if r not in reasons:
                    reasons.append(r)
            if not rule_reasons:
                reasons.append("Verifier rejected identity_baseline rewrite")
    elif rewrite.rule_id not in _LOCAL_RULE_REGISTRY:
        reasons.append(f"Unregistered local algebraic rule {rewrite.rule_id!r}")
    elif rewrite.rule_id not in _LOCAL_VERIFIER_REGISTRY or not callable(
        _LOCAL_VERIFIER_REGISTRY[rewrite.rule_id]
    ):
        reasons.append(
            f"Local algebraic rule {rewrite.rule_id!r} lacks a registered independent verifier"
        )
    else:
        ok_rule, rule_reasons = _LOCAL_VERIFIER_REGISTRY[rewrite.rule_id](site, rewrite)
        if not ok_rule:
            for r in rule_reasons:
                if r not in reasons:
                    reasons.append(r)
            if not rule_reasons:
                reasons.append(f"Independent verifier rejected rule {rewrite.rule_id!r}")

    return (len(reasons) == 0), tuple(reasons)


def discover_local_rewrites(
    site: RewriteSite,
    *,
    include_identity: bool = True,
) -> Tuple[Rewrite, ...]:
    """Discover all verified local algebraic rewrites at `site` in deterministic order."""
    if not isinstance(site, RewriteSite):
        raise TypeError("site must be a RewriteSite")

    discovered: List[Rewrite] = []
    if include_identity:
        id_rw = make_identity_rewrite(site)
        if verify_rewrite_certificate(site, id_rw)[0]:
            discovered.append(id_rw)

    for rule_id, rule_fn in _LOCAL_RULE_REGISTRY.items():
        candidates = rule_fn(site)
        for rw in candidates:
            if rw.rule_id != rule_id:
                continue
            is_valid, _ = verify_rewrite_certificate(site, rw)
            if is_valid:
                discovered.append(rw)

    return tuple(discovered)


# Register the 4 core local algebraic rules onto the extensible registry.
register_local_rule(
    "producer_consumer_fusion",
    _rule_producer_consumer_fusion,
    verifier=_verify_producer_consumer_fusion,
    allowed_replacement_kinds=(
        "fuse_inline_producer_consumer",
        "fuse_with_preserved_producer_write",
    ),
)
register_local_rule(
    "bilinear_reduction_tiling",
    _rule_bilinear_reduction_tiling,
    verifier=_verify_bilinear_reduction_tiling,
    allowed_replacement_kinds=("tiled_bilinear_accumulate",),
)
register_local_rule(
    "reduction_reassociation",
    _rule_reduction_reassociation,
    verifier=_verify_reduction_reassociation,
    allowed_replacement_kinds=("split_and_tree_reduce",),
)
register_local_rule(
    "intermediate_elimination",
    _rule_intermediate_elimination,
    verifier=_verify_intermediate_elimination,
    allowed_replacement_kinds=("elide_intermediate_materialization",),
)


__all__ = [
    "SiteId",
    "SiteIdentifier",
    "SiteKind",
    "VALID_SITE_KINDS",
    "ASSOCIATIVE_COMBINE_OPS",
    "ValuePort",
    "LocalFacts",
    "RewriteSite",
    "AlgebraicCertificate",
    "Rewrite",
    "LocalRuleFn",
    "LocalVerifierFn",
    "make_identity_rewrite",
    "register_local_rule",
    "registered_local_rule_ids",
    "verify_rewrite_certificate",
    "discover_local_rewrites",
]
