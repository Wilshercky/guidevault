"""Deterministic SME Review Note compiler emitting paired ADK EvalSet + checks.json."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, cast

import yaml
from pydantic import ValidationError

from guidevault.errors import (
    CompileError,
    GuidevaultError,
    MissingSweepParamError,
    PathFenceViolationError,
    StaleEvalSpecError,
    TamperOrUnapprovedError,
)
from guidevault.models import (
    ApprovalAction,
    ChecksSpec,
    CompiledEvalCaseSpec,
    DynamicOracleSpec,
    GuidanceCard,
    GuidanceCardStatus,
    PropertyInvariantSpec,
    ReviewNote,
    SweepProfile,
    SweepSlice,
    compute_card_spec_hash,
    normalize_markdown_body,
    validate_safe_identifier,
)
from guidevault.registry import DomainPackRegistry
from guidevault.review_note import (
    load_review_note_file,
    validate_review_note_relpath_on_disk,
)
from guidevault.vault import (
    ensure_within_vault,
    latest_approvals,
    load_approvals,
    load_guidance_cards,
    safe_load_unique_yaml,
)

AUTO_GUIDANCE_INVARIANT_ID = "auto_guidance_injected"
EVALSETS_REL_DIR = Path("evalsets")
SWEEPS_REL_DIR = Path("world") / "sweeps"

_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*(.*?)[ \t]*$")
_TEMPLATE_BRACES_RE = re.compile(r"\{\{([^}]*)\}\}")
_VALID_PLACEHOLDER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_QUOTED_STR_RE = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")
_COLON_BIND_RE = re.compile(r"(?<![:\w]):([A-Za-z_][A-Za-z0-9_]*)")


def _safe_load_unique_yaml(raw_text: str, *, source_label: str) -> Any:
    try:
        return safe_load_unique_yaml(raw_text)
    except (yaml.YAMLError, ValueError, TypeError) as exc:
        raise CompileError(f"{source_label}: invalid YAML block: {exc}") from exc


@dataclass(frozen=True, slots=True)
class FencedBlock:
    """Single Markdown fenced code block with parsed info tokens."""

    info: str
    tokens: tuple[str, ...]
    content: str


@dataclass(frozen=True, slots=True)
class CompiledArtifacts:
    """Paired deterministic evalset.json + checks.json compilation output."""

    card_id: str
    checks: ChecksSpec
    evalset_payload: dict[str, Any]
    evalset_json: str
    checks_json: str
    evalset_relpath: str
    checks_relpath: str
    written: bool = False


def extract_fenced_blocks(markdown_text: str, *, source_label: str) -> tuple[FencedBlock, ...]:
    """Extract all fenced code blocks from a Markdown section, failing closed on unclosed fences."""
    lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[FencedBlock] = []
    idx = 0
    while idx < len(lines):
        open_match = _FENCE_OPEN_RE.match(lines[idx])
        if open_match is None:
            idx += 1
            continue
        fence_seq = open_match.group(1)
        fence_char = fence_seq[0]
        fence_len = len(fence_seq)
        info = open_match.group(2).strip()
        tokens = tuple(tok.lower() for tok in info.split() if tok)

        content_lines: list[str] = []
        idx += 1
        closed = False
        while idx < len(lines):
            stripped = lines[idx].strip()
            if stripped.startswith(fence_char * fence_len) and stripped.strip(fence_char) == "":
                closed = True
                idx += 1
                break
            content_lines.append(lines[idx])
            idx += 1

        if not closed:
            raise CompileError(f"{source_label}: unclosed Markdown code fence ({info!r}).")
        blocks.append(FencedBlock(info=info, tokens=tokens, content="\n".join(content_lines)))
    return tuple(blocks)


def _is_yaml_tag(tokens: tuple[str, ...], tag: str) -> bool:
    return len(tokens) == 2 and tokens[0] in {"yaml", "yml"} and tokens[1] == tag


def try_parse_sweep_profile_block(block: FencedBlock, *, source_label: str) -> SweepProfile | None:
    if not block.tokens or block.tokens[0] not in {"yaml", "yml"}:
        return None
    if len(block.tokens) == 2 and block.tokens[1] in {"invariants", "oracle"}:
        return None
    if len(block.tokens) > 2 or (len(block.tokens) == 2 and block.tokens[1] != "sweep"):
        return None

    is_explicit_sweep = _is_yaml_tag(block.tokens, "sweep")
    parsed = _safe_load_unique_yaml(block.content, source_label=source_label)
    if not isinstance(parsed, dict):
        if is_explicit_sweep:
            raise CompileError(
                f"{source_label}: yaml sweep block must be a YAML mapping, "
                f"got {type(parsed).__name__}."
            )
        return None
    typed = cast(dict[Any, Any], parsed)
    if "sweep_profile" in typed:
        if set(typed.keys()) != {"sweep_profile"}:
            if is_explicit_sweep:
                raise CompileError(
                    f"{source_label}: sweep block has unexpected top-level keys "
                    f"{sorted(str(k) for k in typed)}."
                )
            return None
        candidate: Any = typed["sweep_profile"]
    elif "slices" in typed and "name" in typed:
        candidate = typed
    else:
        if is_explicit_sweep:
            raise CompileError(
                f"{source_label}: invalid yaml sweep block; expected 'name' and 'slices' "
                "or top-level 'sweep_profile'."
            )
        return None

    try:
        profile = SweepProfile.model_validate(candidate)
    except ValidationError as exc:
        raise CompileError(f"{source_label}: invalid Sweep Profile schema: {exc}") from exc
    if not profile.slices:
        raise CompileError(
            f"{source_label}: Sweep Profile {profile.name!r} must contain at least one slice."
        )
    return profile


def parse_review_note_invariants(note: ReviewNote) -> tuple[PropertyInvariantSpec, ...]:
    """Parse Section 3 fenced `yaml invariants` block(s) with strict schema & unique IDs."""
    loc = note.relative_path or note.frontmatter.target_card_id
    blocks = extract_fenced_blocks(
        note.sections.property_invariants.content,
        source_label=f"{loc} Section 3",
    )

    invariants: list[PropertyInvariantSpec] = []
    seen_ids: set[str] = set()

    for block in blocks:
        if not _is_yaml_tag(block.tokens, "invariants"):
            continue
        parsed = _safe_load_unique_yaml(block.content, source_label=f"{loc} Section 3 invariants")
        if not isinstance(parsed, list):
            raise CompileError(
                f"{loc}: Section 3 `yaml invariants` block must be a non-empty YAML list."
            )
        parsed_list = cast(list[Any], parsed)
        if not parsed_list:
            raise CompileError(
                f"{loc}: Section 3 `yaml invariants` block must be a non-empty YAML list."
            )
        for item_idx, raw_item in enumerate(parsed_list, start=1):
            if not isinstance(raw_item, dict):
                raise CompileError(
                    f"{loc}: Section 3 invariant #{item_idx} must be a YAML mapping."
                )
            try:
                spec = PropertyInvariantSpec.model_validate(raw_item)
            except ValidationError as exc:
                raise CompileError(
                    f"{loc}: Section 3 invariant #{item_idx} invalid schema: {exc}"
                ) from exc
            if spec.id == AUTO_GUIDANCE_INVARIANT_ID:
                raise CompileError(
                    f"{loc}: Property Invariant id {AUTO_GUIDANCE_INVARIANT_ID!r} is reserved "
                    "for the auto-injected core.guidance_injected invariant."
                )
            if spec.id in seen_ids:
                raise CompileError(
                    f"{loc}: Duplicate Property Invariant id {spec.id!r} in Section 3."
                )
            seen_ids.add(spec.id)
            invariants.append(spec)

    return tuple(invariants)


def parse_review_note_oracle(note: ReviewNote) -> DynamicOracleSpec | None:
    """Parse optional Section 4 fenced `yaml oracle` block plus optional dialect body fence."""
    loc = note.relative_path or note.frontmatter.target_card_id
    blocks = extract_fenced_blocks(
        note.sections.dynamic_oracle.content,
        source_label=f"{loc} Section 4",
    )

    oracle_blocks: list[FencedBlock] = []
    dialect_blocks: list[FencedBlock] = []

    for block in blocks:
        if _is_yaml_tag(block.tokens, "oracle"):
            oracle_blocks.append(block)
            continue
        if block.tokens and block.tokens[0] in {"yaml", "yml"}:
            # Sweep profile YAML blocks are handled by Sweep Profile resolution.
            continue
        dialect_blocks.append(block)

    if len(oracle_blocks) > 1:
        raise CompileError(f"{loc}: Section 4 must declare at most one `yaml oracle` block.")
    if not oracle_blocks:
        if dialect_blocks:
            raise CompileError(
                f"{loc}: Section 4 contains a dialect code block without a `yaml oracle` header."
            )
        return None
    if len(dialect_blocks) > 1:
        raise CompileError(f"{loc}: Section 4 must declare at most one dialect body code fence.")

    parsed = _safe_load_unique_yaml(
        oracle_blocks[0].content,
        source_label=f"{loc} Section 4 oracle",
    )
    if not isinstance(parsed, dict):
        raise CompileError(f"{loc}: Section 4 `yaml oracle` block must be a YAML mapping.")

    oracle_dict = dict(cast(dict[Any, Any], parsed))
    if any(not isinstance(k, str) for k in oracle_dict):
        raise CompileError(f"{loc}: Section 4 `yaml oracle` keys must be strings.")

    raw_spec = oracle_dict.get("spec")
    if raw_spec is None:
        spec_dict: dict[str, Any] = {}
    elif isinstance(raw_spec, dict):
        spec_dict = dict(cast(dict[str, Any], raw_spec))
    else:
        raise CompileError(f"{loc}: Section 4 `yaml oracle` field 'spec' must be a mapping.")

    if dialect_blocks:
        dblock = dialect_blocks[0]
        dialect_key = dblock.tokens[0] if dblock.tokens else "body"
        if dialect_key in spec_dict:
            raise CompileError(
                f"{loc}: Section 4 dialect fence {dialect_key!r} conflicts with existing "
                f"spec[{dialect_key!r}]."
            )
        spec_dict[dialect_key] = dblock.content.strip()

    oracle_dict["spec"] = spec_dict
    try:
        return DynamicOracleSpec.model_validate(oracle_dict)
    except ValidationError as exc:
        raise CompileError(f"{loc}: invalid Section 4 `yaml oracle` schema: {exc}") from exc


def load_sweep_profile_file(vault_root: Path | str, name: str) -> SweepProfile:
    """Load and strictly validate vault-fenced world/sweeps/<name>.yaml."""
    try:
        safe_name = validate_safe_identifier(name, "sweep_profile")
    except ValueError as exc:
        raise PathFenceViolationError(f"Path fence violation: {exc}") from exc

    root_resolved = Path(vault_root).resolve()
    rel = f"world/sweeps/{safe_name}.yaml"
    target = validate_review_note_relpath_on_disk(
        root_resolved,
        rel,
        field_name="sweep_profile",
        require_traces_html=False,
    )
    if not target.is_file():
        raise CompileError(f"Sweep Profile file {rel!r} does not exist.")

    parsed = _safe_load_unique_yaml(target.read_text(encoding="utf-8"), source_label=rel)
    if not isinstance(parsed, dict):
        raise CompileError(f"{rel}: Sweep Profile YAML must be a mapping.")
    typed = cast(dict[Any, Any], parsed)
    if "sweep_profile" in typed:
        if set(typed.keys()) != {"sweep_profile"}:
            raise CompileError(f"{rel}: unexpected keys alongside 'sweep_profile'.")
        candidate: Any = typed["sweep_profile"]
    else:
        candidate = typed

    try:
        profile = SweepProfile.model_validate(candidate)
    except ValidationError as exc:
        raise CompileError(f"{rel}: invalid Sweep Profile schema: {exc}") from exc
    if profile.name != safe_name:
        raise CompileError(
            f"{rel}: Sweep Profile name {profile.name!r} does not match filename {safe_name!r}."
        )
    if not profile.slices:
        raise CompileError(f"{rel}: Sweep Profile {safe_name!r} must contain at least one slice.")
    return profile


def extract_inline_sweep_profiles(note: ReviewNote) -> tuple[SweepProfile, ...]:
    """Extract inline Sweep Profiles from Section 3 and Section 4, enforcing unique names."""
    loc = note.relative_path or note.frontmatter.target_card_id
    found: list[SweepProfile] = []
    seen_names: set[str] = set()
    for label, text in (
        ("Section 3", note.sections.property_invariants.content),
        ("Section 4", note.sections.dynamic_oracle.content),
    ):
        for block in extract_fenced_blocks(text, source_label=f"{loc} {label}"):
            profile = try_parse_sweep_profile_block(block, source_label=f"{loc} {label}")
            if profile is not None:
                if profile.name in seen_names:
                    raise CompileError(
                        f"{loc} {label}: duplicate inline Sweep Profile name {profile.name!r}."
                    )
                seen_names.add(profile.name)
                found.append(profile)
    return tuple(found)


def _strict_slice_values_equal(expected: Any, observed: Any) -> bool:
    """Recursively compare bound slice values with strict bool/int/float and container types."""
    if isinstance(expected, bool) or isinstance(observed, bool):
        return type(expected) is type(observed) and expected is observed
    if isinstance(expected, (int, float)) or isinstance(observed, (int, float)):
        if type(expected) is not type(observed):
            return False
        if isinstance(expected, float) and math.isnan(expected):
            return isinstance(observed, float) and math.isnan(observed)
        return bool(expected == observed)
    if isinstance(expected, Mapping) and isinstance(observed, Mapping):
        exp_map = cast(Mapping[Any, Any], expected)
        obs_map = cast(Mapping[Any, Any], observed)
        if set(exp_map.keys()) != set(obs_map.keys()):
            return False
        return all(_strict_slice_values_equal(exp_map[k], obs_map[k]) for k in exp_map)
    if isinstance(expected, (list, tuple)) and isinstance(observed, (list, tuple)):
        exp_seq = cast(Sequence[Any], expected)
        obs_seq = cast(Sequence[Any], observed)
        if len(exp_seq) != len(obs_seq):
            return False
        return all(
            _strict_slice_values_equal(e_item, o_item)
            for e_item, o_item in zip(exp_seq, obs_seq, strict=True)
        )
    if isinstance(expected, (Mapping, list, tuple)) or isinstance(observed, (Mapping, list, tuple)):
        return False
    return type(expected) is type(observed) and bool(expected == observed)


def _profile_matches_existing_checks(
    profile: SweepProfile,
    existing_checks: ChecksSpec,
) -> bool:
    """Verify positive evidence that ``profile`` supplied ``existing_checks.cases``."""
    if len(profile.slices) != len(existing_checks.cases):
        return False
    card_id = existing_checks.card_id
    for sweep_slice, case in zip(profile.slices, existing_checks.cases, strict=True):
        expected_eval_id = f"{card_id}__{sweep_slice.slice_id}"
        if case.slice_id != sweep_slice.slice_id or case.eval_id != expected_eval_id:
            return False
        if not _strict_slice_values_equal(sweep_slice.params, case.params):
            return False
    return True


def load_archived_inline_sweep_profiles(
    vault_root: Path | str,
    source_review_notes: Sequence[str],
    *,
    domain: str,
    target_profile_name: str | None = None,
    existing_checks: ChecksSpec | None = None,
) -> tuple[SweepProfile, ...]:
    """Return the active selected inline Sweep Profile from archived same-domain notes.

    Walks ``source_review_notes`` newest-first and fails closed: only returns an inline
    Sweep Profile when the newest archived Review Note that bound a Sweep Profile actually
    selected that inline definition in ``domain`` AND (when ``existing_checks`` is provided)
    matches the compiled slice IDs, eval IDs, and strictly typed bound parameters on disk.
    Never resurrects unselected, shadowed, or superseded historical inline blocks.
    """
    root_resolved = Path(vault_root).resolve()

    for rel_note in reversed(source_review_notes):
        try:
            target = validate_review_note_relpath_on_disk(
                root_resolved,
                rel_note,
                field_name="source_review_note",
                require_traces_html=False,
            )
        except PathFenceViolationError:
            break
        if not target.is_file() or target.is_symlink():
            break
        try:
            archived_note = load_review_note_file(root_resolved, target)
        except GuidevaultError:
            break
        if archived_note.frontmatter.domain != domain:
            break
        try:
            profiles = extract_inline_sweep_profiles(archived_note)
        except CompileError:
            break

        inline_by_name = {prof.name: prof for prof in profiles}
        selected = archived_note.frontmatter.sweep_profile
        if selected is not None:
            if selected in inline_by_name and (
                target_profile_name is None or selected == target_profile_name
            ):
                candidate = inline_by_name[selected]
                if existing_checks is not None and not _profile_matches_existing_checks(
                    candidate, existing_checks
                ):
                    break
                return (candidate,)
            break

        if len(inline_by_name) == 1:
            sole = next(iter(inline_by_name.values()))
            if target_profile_name is None or sole.name == target_profile_name:
                if existing_checks is not None and not _profile_matches_existing_checks(
                    sole, existing_checks
                ):
                    break
                return (sole,)
            break
        if len(inline_by_name) > 1:
            break

    return ()


def resolve_sweep_profile(
    vault_root: Path | str,
    *,
    profile_name: str | None,
    domain: str,
    registry: DomainPackRegistry,
    inline_profiles: Sequence[SweepProfile] = (),
    fallback_cases: Sequence[CompiledEvalCaseSpec] = (),
) -> SweepProfile:
    """Resolve a non-empty Sweep Profile from world/sweeps/, DomainPack, inline block, or cases."""
    root_resolved = Path(vault_root).resolve()

    seen_inline_names: set[str] = set()
    for inline in inline_profiles:
        if inline.name in seen_inline_names:
            raise CompileError(f"Duplicate inline Sweep Profile name {inline.name!r}.")
        seen_inline_names.add(inline.name)

    if profile_name is not None:
        try:
            safe_name = validate_safe_identifier(profile_name, "sweep_profile")
        except ValueError as exc:
            raise PathFenceViolationError(f"Path fence violation: {exc}") from exc

        rel = f"world/sweeps/{safe_name}.yaml"
        candidate = validate_review_note_relpath_on_disk(
            root_resolved,
            rel,
            field_name="sweep_profile",
            require_traces_html=False,
        )
        if candidate.exists() or candidate.is_symlink():
            return load_sweep_profile_file(root_resolved, safe_name)

        # Try owning Domain Pack sweep_profiles strictly (no cross-domain registration-order drift)
        try:
            pack_profile = registry.resolve_sweep_profile(safe_name, domain=domain)
        except GuidevaultError:
            pack_profile = None
        if pack_profile is not None:
            if not pack_profile.slices:
                raise CompileError(
                    f"Sweep Profile {safe_name!r} in Domain Pack must contain at least one slice."
                )
            return pack_profile

        # Try matching inline Sweep Profile
        for inline in inline_profiles:
            if inline.name == safe_name:
                return inline

        raise CompileError(
            f"Sweep Profile {safe_name!r} not found in world/sweeps/{safe_name}.yaml "
            f"or any registered Domain Pack (domain={domain!r})."
        )

    if len(inline_profiles) > 1:
        raise CompileError("Review Note contains multiple inline Sweep Profiles; specify one.")
    if len(inline_profiles) == 1:
        return inline_profiles[0]
    if fallback_cases:
        return SweepProfile(
            name="default",
            slices=tuple(
                SweepSlice(slice_id=c.slice_id, params=dict(c.params)) for c in fallback_cases
            ),
        )
    return SweepProfile(
        name="default",
        slices=(SweepSlice(slice_id="default", params={}),),
    )


def extract_template_placeholders(template: str) -> tuple[str, ...]:
    """Extract sorted unique {{param}} placeholders from prompt_template."""
    found: set[str] = set()
    for match in _TEMPLATE_BRACES_RE.finditer(template):
        raw_name = match.group(1).strip()
        if not raw_name or not _VALID_PLACEHOLDER_RE.match(raw_name):
            raise CompileError(
                f"Malformed placeholder {match.group(0)!r} in prompt_template; "
                "use {{identifier}}."
            )
        found.add(raw_name)
    return tuple(sorted(found))


def _walk_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        out: list[str] = []
        for v in cast(Mapping[Any, Any], value).values():
            out.extend(_walk_strings(v))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for item in cast(Sequence[Any], value):
            out.extend(_walk_strings(item))
        return out
    return []


def extract_oracle_placeholders(
    spec: Mapping[str, Any],
    *,
    runner: Any = None,
) -> tuple[str, ...]:
    """Extract sorted unique {{param}} and :param bind placeholders from a Dynamic Oracle spec."""
    found: set[str] = set()
    if runner is not None:
        required_fn = getattr(runner, "required_params", None)
        if callable(required_fn):
            extra_params = cast(Sequence[str], required_fn(spec))
            for item in extra_params:
                stripped = str(item).strip()
                if stripped:
                    found.add(stripped)

    for text in _walk_strings(spec):
        for match in _TEMPLATE_BRACES_RE.finditer(text):
            raw_name = match.group(1).strip()
            if not raw_name or not _VALID_PLACEHOLDER_RE.match(raw_name):
                raise CompileError(
                    f"Malformed placeholder {match.group(0)!r} in Dynamic Oracle spec."
                )
            found.add(raw_name)
        without_quotes = _QUOTED_STR_RE.sub("''", text)
        for bind_match in _COLON_BIND_RE.finditer(without_quotes):
            found.add(bind_match.group(1))

    return tuple(sorted(found))


def expand_prompt_template(
    template: str,
    params: Mapping[str, Any],
    *,
    slice_id: str,
) -> str:
    """Substitute {{param}} placeholders using slice params, failing closed if any missing."""
    required = extract_template_placeholders(template)
    for key in required:
        if key not in params or params[key] is None:
            raise MissingSweepParamError(
                f"Missing required Sweep Profile parameter {key!r} for prompt_template "
                f"in slice {slice_id!r}."
            )

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1).strip()
        return str(params[name])

    return _TEMPLATE_BRACES_RE.sub(_replace, template)


def validate_checks_and_placeholders(
    *,
    card_id: str,
    domain: str,
    prompt_template: str,
    invariants: Sequence[PropertyInvariantSpec],
    dynamic_oracle: DynamicOracleSpec | None,
    profile: SweepProfile,
    registry: DomainPackRegistry,
) -> tuple[CompiledEvalCaseSpec, ...]:
    """Validate all check kinds/params and verify every placeholder binds in every sweep slice."""
    for inv in invariants:
        checker = registry.resolve_invariant_checker(inv.kind, domain=domain)
        try:
            checker.validate_params(inv.params)
        except ValidationError as exc:
            raise CompileError(
                f"Invalid params for Property Invariant {inv.id!r} ({inv.kind}): {exc}"
            ) from exc

    oracle_placeholders: tuple[str, ...] = ()
    if dynamic_oracle is not None:
        runner = registry.resolve_oracle_runner(dynamic_oracle.kind, domain=domain)
        try:
            runner.validate_spec(dynamic_oracle.spec)
        except ValidationError as exc:
            raise CompileError(
                f"Invalid spec for Dynamic Oracle ({dynamic_oracle.kind}): {exc}"
            ) from exc
        oracle_placeholders = extract_oracle_placeholders(dynamic_oracle.spec, runner=runner)

    if not profile.slices:
        raise CompileError(f"Sweep Profile {profile.name!r} must contain at least one slice.")

    prompt_placeholders = extract_template_placeholders(prompt_template)
    cases: list[CompiledEvalCaseSpec] = []
    for sweep_slice in profile.slices:
        for key in prompt_placeholders:
            if key not in sweep_slice.params or sweep_slice.params[key] is None:
                raise MissingSweepParamError(
                    f"Missing required Sweep Profile parameter {key!r} for prompt_template "
                    f"in slice {sweep_slice.slice_id!r} of profile {profile.name!r}."
                )
        for key in oracle_placeholders:
            if key not in sweep_slice.params or sweep_slice.params[key] is None:
                raise MissingSweepParamError(
                    f"Missing required Sweep Profile parameter {key!r} for Dynamic Oracle "
                    f"in slice {sweep_slice.slice_id!r} of profile {profile.name!r}."
                )
        expanded = expand_prompt_template(
            prompt_template,
            sweep_slice.params,
            slice_id=sweep_slice.slice_id,
        )
        try:
            cases.append(
                CompiledEvalCaseSpec(
                    eval_id=f"{card_id}__{sweep_slice.slice_id}",
                    slice_id=sweep_slice.slice_id,
                    params=dict(sweep_slice.params),
                    user_prompt=expanded,
                )
            )
        except ValidationError as exc:
            raise CompileError(
                f"Invalid compiled eval case for slice {sweep_slice.slice_id!r}: {exc}"
            ) from exc
    return tuple(cases)


def with_auto_guidance_invariant(
    *,
    card_id: str,
    card_spec_hash: str,
    invariants: Sequence[PropertyInvariantSpec],
) -> tuple[PropertyInvariantSpec, ...]:
    """Prepend canonical self-card core.guidance_injected without duplicates or silent rewrites."""
    auto_spec = PropertyInvariantSpec(
        id=AUTO_GUIDANCE_INVARIANT_ID,
        label=f"Guidance Card {card_id} injected with approved spec_hash",
        kind="core.guidance_injected",
        params={"card_id": card_id, "spec_hash": card_spec_hash},
    )
    others: list[PropertyInvariantSpec] = []
    for inv in invariants:
        if inv.id == AUTO_GUIDANCE_INVARIANT_ID:
            continue
        if (
            inv.kind == "core.guidance_injected"
            and str(inv.params.get("card_id", "")).strip() == card_id
        ):
            explicit_hash = inv.params.get("spec_hash")
            if explicit_hash is not None and explicit_hash != card_spec_hash:
                raise CompileError(
                    f"Self-targeted core.guidance_injected invariant {inv.id!r} specifies "
                    f"mismatched spec_hash {explicit_hash!r}; expected {card_spec_hash!r}."
                )
            continue
        others.append(inv)
    return (auto_spec, *others)


def serialize_canonical_json(payload: Any) -> str:
    """Canonical sorted JSON serialization guaranteeing byte-identical repeated runs."""
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def build_adk_evalset_payload(
    checks: ChecksSpec,
    *,
    description: str = "",
) -> dict[str, Any]:
    """Build native google-adk v2.17.1 EvalSet JSON dict without importing google-adk."""
    eval_cases: list[dict[str, Any]] = []
    for case in checks.cases:
        eval_cases.append(
            {
                "conversation": [
                    {
                        "creation_timestamp": 0.0,
                        "final_response": None,
                        "intermediate_data": None,
                        "invocation_id": f"{case.eval_id}__1",
                        "user_content": {
                            "parts": [{"text": case.user_prompt}],
                            "role": "user",
                        },
                    }
                ],
                "creation_timestamp": 0.0,
                "eval_id": case.eval_id,
                "session_input": {
                    "app_name": "guidevault",
                    "state": {},
                    "user_id": "eval_user",
                },
            }
        )
    return {
        "creation_timestamp": 0.0,
        "description": description or f"Compiled evaluation set for Guidance Card {checks.card_id}",
        "eval_cases": eval_cases,
        "eval_set_id": checks.eval_set_id,
        "name": checks.card_id,
    }


def atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 text via sibling temp file + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def build_compiled_artifacts(
    *,
    card_id: str,
    card_spec_hash: str,
    domain: str,
    prompt_template: str,
    sweep_profile_name: str | None,
    source_review_notes: Sequence[str],
    authored_invariants: Sequence[PropertyInvariantSpec],
    dynamic_oracle: DynamicOracleSpec | None,
    profile: SweepProfile,
    registry: DomainPackRegistry,
    description: str = "",
) -> CompiledArtifacts:
    """Validate and materialize paired ChecksSpec + ADK EvalSet JSON strings in memory."""
    safe_card_id = validate_safe_identifier(card_id, "card_id")

    # Validate authored invariants strictly BEFORE auto-injection / normalization so invalid
    # params (e.g. bad spec_hash on self-targeted core.guidance_injected) are never rewritten.
    for inv in authored_invariants:
        checker = registry.resolve_invariant_checker(inv.kind, domain=domain)
        try:
            checker.validate_params(inv.params)
        except ValidationError as exc:
            raise CompileError(
                f"Invalid params for Property Invariant {inv.id!r} ({inv.kind}): {exc}"
            ) from exc

    all_invariants = with_auto_guidance_invariant(
        card_id=safe_card_id,
        card_spec_hash=card_spec_hash,
        invariants=authored_invariants,
    )
    cases = validate_checks_and_placeholders(
        card_id=safe_card_id,
        domain=domain,
        prompt_template=prompt_template,
        invariants=all_invariants,
        dynamic_oracle=dynamic_oracle,
        profile=profile,
        registry=registry,
    )

    dedup_notes = tuple(dict.fromkeys(source_review_notes))
    checks = ChecksSpec(
        schema_version="1.0",
        card_id=safe_card_id,
        card_spec_hash=card_spec_hash,
        domain=domain,
        eval_set_id=safe_card_id,
        prompt_template=prompt_template,
        sweep_profile=sweep_profile_name,
        source_review_notes=dedup_notes,
        property_invariants=all_invariants,
        dynamic_oracle=dynamic_oracle,
        cases=cases,
    )
    evalset_payload = build_adk_evalset_payload(checks, description=description)
    evalset_json = serialize_canonical_json(evalset_payload)
    checks_json = serialize_canonical_json(checks.model_dump(mode="json"))

    return CompiledArtifacts(
        card_id=safe_card_id,
        checks=checks,
        evalset_payload=evalset_payload,
        evalset_json=evalset_json,
        checks_json=checks_json,
        evalset_relpath=f"evalsets/{safe_card_id}.evalset.json",
        checks_relpath=f"evalsets/{safe_card_id}.checks.json",
        written=False,
    )


def _resolve_inbox_note_path(vault_root: Path, note_path: Path | str) -> Path:
    root_resolved = vault_root.resolve()
    raw = Path(note_path)
    candidate = raw if raw.is_absolute() else (root_resolved / raw)
    try:
        resolved = ensure_within_vault(root_resolved, candidate)
    except GuidevaultError as exc:
        raise PathFenceViolationError(exc.message) from exc

    rel = resolved.relative_to(root_resolved).as_posix()
    posix = PurePosixPath(rel)
    if not posix.parts or posix.parts[0] != "inbox":
        raise PathFenceViolationError(
            f"Path fence violation: Review Note {rel!r} must reside inside inbox/."
        )
    validate_review_note_relpath_on_disk(
        root_resolved,
        rel,
        field_name="review_note",
        require_traces_html=False,
    )
    if not resolved.is_file():
        raise CompileError(f"Review Note file {rel!r} does not exist.")
    return resolved


def compile_review_note(
    vault_root: Path | str,
    note_path: Path | str,
    *,
    registry: DomainPackRegistry | None = None,
    dry_run: bool = True,
) -> CompiledArtifacts:
    """Compile a Review Note from inbox/ (dry-run only; never touches guidance/ or approvals)."""
    if not dry_run:
        raise CompileError(
            "Compiling an inbox/ Review Note requires --dry-run; use `guidevault promote` "
            "for the human-gated transition to guidance/, state/approvals.jsonl, and evalsets/."
        )

    root_resolved = Path(vault_root).resolve()
    resolved_note = _resolve_inbox_note_path(root_resolved, note_path)
    note = load_review_note_file(root_resolved, resolved_note)
    effective_registry = registry if registry is not None else DomainPackRegistry()

    authored_invariants = parse_review_note_invariants(note)
    dynamic_oracle = parse_review_note_oracle(note)
    if not authored_invariants and dynamic_oracle is None:
        raise CompileError(
            f"{note.relative_path}: Review Note requires >= 1 structured Property Invariant "
            "(Section 3 `yaml invariants`) or Dynamic Oracle (Section 4 `yaml oracle`)."
        )

    # Validate invariant checkers & oracle runner upfront before Sweep Profile lookup so
    # UNKNOWN_CHECK_KIND and MISSING_DOMAIN_PACK fail closed with their exact error codes.
    for inv in authored_invariants:
        checker = effective_registry.resolve_invariant_checker(
            inv.kind,
            domain=note.frontmatter.domain,
        )
        try:
            checker.validate_params(inv.params)
        except ValidationError as exc:
            raise CompileError(
                f"Invalid params for Property Invariant {inv.id!r} ({inv.kind}): {exc}"
            ) from exc
    if dynamic_oracle is not None:
        runner = effective_registry.resolve_oracle_runner(
            dynamic_oracle.kind,
            domain=note.frontmatter.domain,
        )
        try:
            runner.validate_spec(dynamic_oracle.spec)
        except ValidationError as exc:
            raise CompileError(
                f"Invalid spec for Dynamic Oracle ({dynamic_oracle.kind}): {exc}"
            ) from exc

    inline_profiles = extract_inline_sweep_profiles(note)
    profile = resolve_sweep_profile(
        root_resolved,
        profile_name=note.frontmatter.sweep_profile,
        domain=note.frontmatter.domain,
        registry=effective_registry,
        inline_profiles=inline_profiles,
    )

    prospective_body = normalize_markdown_body(note.sections.general_rule.content)
    prospective_hash = compute_card_spec_hash(
        card_id=note.frontmatter.target_card_id,
        domain=note.frontmatter.domain,
        tags=note.frontmatter.tags,
        applies_to=note.frontmatter.applies_to,
        priority=note.frontmatter.priority,
        body=prospective_body,
    )

    rel_note = note.relative_path or resolved_note.relative_to(root_resolved).as_posix()
    return build_compiled_artifacts(
        card_id=note.frontmatter.target_card_id,
        card_spec_hash=prospective_hash,
        domain=note.frontmatter.domain,
        prompt_template=note.frontmatter.prompt_template,
        sweep_profile_name=note.frontmatter.sweep_profile,
        source_review_notes=(rel_note,),
        authored_invariants=authored_invariants,
        dynamic_oracle=dynamic_oracle,
        profile=profile,
        registry=effective_registry,
        description=note.frontmatter.title,
    )


def load_checks_spec(vault_root: Path | str, card_id: str) -> ChecksSpec:
    """Load and strictly validate evalsets/<card_id>.checks.json (path-fenced)."""
    try:
        safe_id = validate_safe_identifier(card_id, "card_id")
    except ValueError as exc:
        raise PathFenceViolationError(f"Path fence violation: {exc}") from exc

    root_resolved = Path(vault_root).resolve()
    rel = f"evalsets/{safe_id}.checks.json"
    target = validate_review_note_relpath_on_disk(
        root_resolved,
        rel,
        field_name="checks.json",
        require_traces_html=False,
    )
    if not target.is_file():
        raise CompileError(f"Compiled checks file {rel!r} does not exist.")

    try:
        raw_obj: Any = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CompileError(f"{rel}: malformed JSON: {exc.msg}") from exc

    try:
        checks = ChecksSpec.model_validate(raw_obj)
    except ValidationError as exc:
        raise CompileError(f"{rel}: invalid ChecksSpec schema: {exc}") from exc

    if checks.card_id != safe_id:
        raise CompileError(
            f"{rel}: card_id {checks.card_id!r} does not match filename {safe_id!r}."
        )
    return checks


def list_compiled_card_ids(vault_root: Path | str) -> tuple[str, ...]:
    """Return sorted card_ids having evalsets/<card_id>.checks.json (path-fenced)."""
    root_resolved = Path(vault_root).resolve()
    evalsets_dir = root_resolved / EVALSETS_REL_DIR
    if not evalsets_dir.exists() and not evalsets_dir.is_symlink():
        return ()
    if evalsets_dir.is_symlink():
        raise PathFenceViolationError("Path fence violation: evalsets/ must not be a symlink.")
    try:
        ensure_within_vault(root_resolved, evalsets_dir)
    except GuidevaultError as exc:
        raise PathFenceViolationError(exc.message) from exc
    if not evalsets_dir.is_dir():
        return ()

    card_ids: list[str] = []
    for entry in sorted(evalsets_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink():
            raise PathFenceViolationError(
                f"Path fence violation: evalsets/{entry.name} must not be a symlink."
            )
        if entry.is_file() and entry.name.endswith(".checks.json"):
            card_id = entry.name[: -len(".checks.json")]
            validate_safe_identifier(card_id, "card_id")
            card_ids.append(card_id)
    return tuple(sorted(card_ids))


def verify_checks_spec_freshness(
    vault_root: Path | str,
    checks: ChecksSpec,
) -> GuidanceCard:
    """Fail closed with STALE_EVAL_SPEC if checks.json diverges from latest active approval."""
    root_resolved = Path(vault_root).resolve()
    cards_by_id = {c.id: c for c in load_guidance_cards(root_resolved)}
    try:
        approvals_map = latest_approvals(load_approvals(root_resolved))
    except TamperOrUnapprovedError as exc:
        raise StaleEvalSpecError(
            f"Approval ledger invalid while verifying {checks.card_id!r}: {exc.message}"
        ) from exc

    card = cards_by_id.get(checks.card_id)
    if card is None:
        raise StaleEvalSpecError(
            f"Guidance Card {checks.card_id!r} referenced by evalsets/{checks.card_id}.checks.json "
            "does not exist in guidance/."
        )
    if card.status is not GuidanceCardStatus.ACTIVE:
        raise StaleEvalSpecError(
            f"Guidance Card {checks.card_id!r} is not active (status={card.status})."
        )
    latest = approvals_map.get(checks.card_id)
    if latest is None:
        raise StaleEvalSpecError(
            f"Active Guidance Card {checks.card_id!r} has no Approval Record in "
            "state/approvals.jsonl."
        )
    if latest.action is not ApprovalAction.APPROVE:
        raise StaleEvalSpecError(
            f"Guidance Card {checks.card_id!r} was revoked (latest action={latest.action})."
        )
    if latest.spec_hash != card.spec_hash:
        raise StaleEvalSpecError(
            f"Guidance Card {checks.card_id!r} on disk was tampered "
            f"(approved {latest.spec_hash[:12]}..., disk {card.spec_hash[:12]}...)."
        )
    if checks.card_spec_hash != latest.spec_hash:
        raise StaleEvalSpecError(
            f"evalsets/{checks.card_id}.checks.json card_spec_hash "
            f"({checks.card_spec_hash[:12]}...) differs from latest active Approval Record "
            f"({latest.spec_hash[:12]}...); run `guidevault compile --card {checks.card_id} "
            "--sync-hash` after verifying checks still match."
        )

    has_canonical_self_check = False
    for inv in checks.property_invariants:
        if (
            inv.kind == "core.guidance_injected"
            and str(inv.params.get("card_id", "")).strip() == checks.card_id
        ):
            if inv.params.get("spec_hash") != latest.spec_hash:
                raise StaleEvalSpecError(
                    f"evalsets/{checks.card_id}.checks.json invariant {inv.id!r} pins stale "
                    f"spec_hash; run `guidevault compile --card {checks.card_id} --sync-hash`."
                )
            has_canonical_self_check = True
    if not has_canonical_self_check:
        raise StaleEvalSpecError(
            f"evalsets/{checks.card_id}.checks.json is missing required self-card "
            "'core.guidance_injected' invariant."
        )

    return card


def compile_card_evalset(
    vault_root: Path | str,
    card_id: str,
    *,
    registry: DomainPackRegistry | None = None,
    sync_hash: bool = False,
    dry_run: bool = False,
) -> CompiledArtifacts:
    """Recompile evalsets/<card_id>.{evalset,checks}.json (never modifies guidance/ or ledger)."""
    root_resolved = Path(vault_root).resolve()
    existing = load_checks_spec(root_resolved, card_id)
    effective_registry = registry if registry is not None else DomainPackRegistry()

    cards_by_id = {c.id: c for c in load_guidance_cards(root_resolved)}
    approvals_map = latest_approvals(load_approvals(root_resolved))
    card = cards_by_id.get(existing.card_id)
    if card is None:
        raise StaleEvalSpecError(f"Guidance Card {existing.card_id!r} does not exist in guidance/.")
    if card.status is not GuidanceCardStatus.ACTIVE:
        raise StaleEvalSpecError(
            f"Guidance Card {existing.card_id!r} is not active (status={card.status})."
        )
    latest = approvals_map.get(existing.card_id)
    if latest is None or latest.action is not ApprovalAction.APPROVE:
        raise StaleEvalSpecError(
            f"Guidance Card {existing.card_id!r} lacks an active approve Approval Record."
        )
    if latest.spec_hash != card.spec_hash:
        raise TamperOrUnapprovedError(
            f"Guidance Card {existing.card_id!r} on disk does not match its latest approval hash."
        )

    if existing.card_spec_hash != latest.spec_hash and not sync_hash:
        raise StaleEvalSpecError(
            f"evalsets/{existing.card_id}.checks.json card_spec_hash "
            f"({existing.card_spec_hash[:12]}...) is stale relative to latest active approval "
            f"({latest.spec_hash[:12]}...); pass --sync-hash to update."
        )

    target_hash = latest.spec_hash
    authored_invariants = tuple(
        inv for inv in existing.property_invariants if inv.id != AUTO_GUIDANCE_INVARIANT_ID
    )
    can_fallback_inline = existing.sweep_profile is None and card.domain == existing.domain
    archived_inline_profiles = (
        load_archived_inline_sweep_profiles(
            root_resolved,
            existing.source_review_notes,
            domain=card.domain,
            target_profile_name=existing.sweep_profile,
            existing_checks=existing,
        )
        if existing.sweep_profile is not None
        else ()
    )
    profile = resolve_sweep_profile(
        root_resolved,
        profile_name=existing.sweep_profile,
        domain=card.domain,
        registry=effective_registry,
        inline_profiles=archived_inline_profiles,
        fallback_cases=existing.cases if can_fallback_inline else (),
    )

    artifacts = build_compiled_artifacts(
        card_id=card.id,
        card_spec_hash=target_hash,
        domain=card.domain,
        prompt_template=existing.prompt_template,
        sweep_profile_name=existing.sweep_profile,
        source_review_notes=existing.source_review_notes,
        authored_invariants=authored_invariants,
        dynamic_oracle=existing.dynamic_oracle,
        profile=profile,
        registry=effective_registry,
        description=card.title,
    )

    if dry_run:
        return artifacts

    evalset_target = validate_review_note_relpath_on_disk(
        root_resolved,
        artifacts.evalset_relpath,
        field_name="evalset.json",
        require_traces_html=False,
    )
    checks_target = validate_review_note_relpath_on_disk(
        root_resolved,
        artifacts.checks_relpath,
        field_name="checks.json",
        require_traces_html=False,
    )
    atomic_write_text(evalset_target, artifacts.evalset_json)
    atomic_write_text(checks_target, artifacts.checks_json)
    return CompiledArtifacts(
        card_id=artifacts.card_id,
        checks=artifacts.checks,
        evalset_payload=artifacts.evalset_payload,
        evalset_json=artifacts.evalset_json,
        checks_json=artifacts.checks_json,
        evalset_relpath=artifacts.evalset_relpath,
        checks_relpath=artifacts.checks_relpath,
        written=True,
    )


def compile_all_evalsets(
    vault_root: Path | str,
    *,
    registry: DomainPackRegistry | None = None,
    sync_hash: bool = False,
    dry_run: bool = False,
) -> tuple[CompiledArtifacts, ...]:
    """Recompile all evalsets/*.checks.json (validating all before writing any)."""
    root_resolved = Path(vault_root).resolve()
    card_ids = list_compiled_card_ids(root_resolved)
    effective_registry = registry if registry is not None else DomainPackRegistry()

    staged: list[CompiledArtifacts] = []
    for cid in card_ids:
        staged.append(
            compile_card_evalset(
                root_resolved,
                cid,
                registry=effective_registry,
                sync_hash=sync_hash,
                dry_run=True,
            )
        )
    if dry_run:
        return tuple(staged)

    written_results: list[CompiledArtifacts] = []
    for art in staged:
        evalset_target = validate_review_note_relpath_on_disk(
            root_resolved,
            art.evalset_relpath,
            field_name="evalset.json",
            require_traces_html=False,
        )
        checks_target = validate_review_note_relpath_on_disk(
            root_resolved,
            art.checks_relpath,
            field_name="checks.json",
            require_traces_html=False,
        )
        atomic_write_text(evalset_target, art.evalset_json)
        atomic_write_text(checks_target, art.checks_json)
        written_results.append(
            CompiledArtifacts(
                card_id=art.card_id,
                checks=art.checks,
                evalset_payload=art.evalset_payload,
                evalset_json=art.evalset_json,
                checks_json=art.checks_json,
                evalset_relpath=art.evalset_relpath,
                checks_relpath=art.checks_relpath,
                written=True,
            )
        )
    return tuple(written_results)


__all__ = [
    "AUTO_GUIDANCE_INVARIANT_ID",
    "EVALSETS_REL_DIR",
    "SWEEPS_REL_DIR",
    "CompiledArtifacts",
    "FencedBlock",
    "atomic_write_text",
    "build_adk_evalset_payload",
    "build_compiled_artifacts",
    "compile_all_evalsets",
    "compile_card_evalset",
    "compile_review_note",
    "expand_prompt_template",
    "extract_fenced_blocks",
    "extract_inline_sweep_profiles",
    "extract_oracle_placeholders",
    "extract_template_placeholders",
    "list_compiled_card_ids",
    "load_archived_inline_sweep_profiles",
    "load_checks_spec",
    "load_sweep_profile_file",
    "parse_review_note_invariants",
    "parse_review_note_oracle",
    "resolve_sweep_profile",
    "serialize_canonical_json",
    "try_parse_sweep_profile_block",
    "validate_checks_and_placeholders",
    "verify_checks_spec_freshness",
    "with_auto_guidance_invariant",
]
