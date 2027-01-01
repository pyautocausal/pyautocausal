"""Canonical estimation result types shared across all causal estimators."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import html
import math
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from .spec import CausalSpec, sanitize_provenance


def _fmt_number(value: Optional[float], *, is_pvalue: bool = False) -> str:
    if value is None:
        return "—"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(numeric):
        return "—"
    if is_pvalue:
        if numeric < 1e-4:
            return f"{numeric:.2e}"
        return f"{numeric:.4f}"
    if numeric == 0.0:
        return "0.0000"
    abs_val = abs(numeric)
    if abs_val >= 1e5 or abs_val < 1e-3:
        return f"{numeric:.4g}"
    return f"{numeric:.4f}"


def _format_ci(effect: "EffectEstimate") -> str:
    if effect.ci_low is None or effect.ci_high is None:
        return "—"
    return f"[{_fmt_number(effect.ci_low)}, {_fmt_number(effect.ci_high)}]"


def _scalar_diagnostics(diagnostics: Mapping[str, Any], *, max_items: int = 12) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for key, val in diagnostics.items():
        if key == "warnings":
            continue
        if isinstance(val, bool):
            items.append((str(key), str(val)))
        elif isinstance(val, int):
            items.append((str(key), str(val)))
        elif isinstance(val, float):
            items.append((str(key), _fmt_number(val, is_pvalue="p_value" in str(key))))
        elif isinstance(val, str) and len(val) <= 80:
            items.append((str(key), val))
        if len(items) >= max_items:
            break
    return items


def _escape_md(value: Any) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    return html.escape(text, quote=False).replace("|", "\\|")


def _ci_header_and_cell(eff: EffectEstimate, *, uniform_ci_pct: Optional[int]) -> str:
    ci_str = _format_ci(eff)
    if uniform_ci_pct is None and ci_str != "—":
        return f"{ci_str} ({int(round(eff.ci_level * 100))}%)"
    return ci_str


def _uniform_ci_pct(items: Sequence[EffectEstimate]) -> Optional[int]:
    levels = {
        int(round(eff.ci_level * 100))
        for eff in items
        if eff.ci_low is not None and eff.ci_high is not None
    }
    if len(levels) == 1:
        return next(iter(levels))
    if not levels and items:
        all_levels = {int(round(eff.ci_level * 100)) for eff in items}
        return next(iter(all_levels)) if len(all_levels) == 1 else None
    return None


class InferenceStatus(str, Enum):
    """Explicit classification of statistical inference validity."""

    VALID = "valid"
    ASYMPTOTIC = "asymptotic"
    PARTIAL = "partial"
    EXPERIMENTAL = "experimental"
    UNAVAILABLE = "unavailable"
    DEGENERATE = "degenerate"


@dataclass(frozen=True)
class EffectEstimate:
    """Single estimated causal effect with uncertainty and inference metadata."""

    estimand: str
    estimate: float
    se: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    p_value: Optional[float] = None
    t_stat: Optional[float] = None
    ci_level: float = 0.95
    inference_status: InferenceStatus = InferenceStatus.VALID
    inference_method: Optional[str] = None
    label: Optional[str] = None
    notes: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.inference_status, str) and not isinstance(
            self.inference_status, InferenceStatus
        ):
            object.__setattr__(self, "inference_status", InferenceStatus(self.inference_status))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "estimand": self.estimand,
            "estimate": self.estimate,
            "se": self.se,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "t_stat": self.t_stat,
            "ci_level": self.ci_level,
            "inference_status": self.inference_status.value,
            "inference_method": self.inference_method,
        }
        if self.label is not None:
            payload["label"] = self.label
        if self.notes is not None:
            payload["notes"] = self.notes
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True)
class EstimationResult:
    """Canonical output returned by every ``Estimator.fit(spec)`` implementation.

    Downstream reporting, plotting, and provenance code inspect ``primary_effect``,
    ``effects``, ``cate``, ``diagnostics``, and ``capabilities`` rather than
    branching on estimator-specific model types. ``raw_model`` remains available
    as an explicit escape hatch for backend-specific inspection.
    """

    method: str
    spec: CausalSpec = field(repr=False)
    primary_effect: Optional[EffectEstimate] = None
    effects: tuple[EffectEstimate, ...] = ()
    cate: Optional[pd.Series] = field(default=None, repr=False)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    capabilities: frozenset[str] = frozenset()
    raw_model: Any = field(default=None, repr=False)
    summary_text: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.effects, tuple):
            object.__setattr__(self, "effects", tuple(self.effects))
        if not isinstance(self.capabilities, frozenset):
            object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))

    def has_capability(self, capability: str) -> bool:
        """Return True if this result exposes the named reporting/plotting capability."""
        return capability in self.capabilities

    def effects_frame(self, *, include_primary: bool = True) -> pd.DataFrame:
        """Return estimates as a tidy DataFrame.

        Parameters
        ----------
        include_primary:
            When ``True`` (default), prepend ``primary_effect`` if present and
            not already in ``effects``. When ``False``, return only ``effects``.
        """
        rows: list[dict[str, Any]] = []
        items: list[EffectEstimate] = []
        if include_primary and self.primary_effect is not None and self.primary_effect not in self.effects:
            items.append(self.primary_effect)
        items.extend(self.effects)
        for item in items:
            row = item.to_dict()
            meta = row.pop("metadata", {})
            for key, val in meta.items():
                if key not in row:
                    row[key] = val
            rows.append(row)
        return pd.DataFrame(rows)

    def to_provenance(self) -> dict[str, Any]:
        """Return compact, strict-JSON-safe provenance excluding raw datasets and models."""
        provenance = self.spec.to_provenance()
        provenance["method"] = self.method
        provenance["capabilities"] = sorted(self.capabilities)
        if self.primary_effect is not None:
            provenance["primary_effect"] = sanitize_provenance(self.primary_effect.to_dict())
        if self.effects:
            provenance["effects"] = [sanitize_provenance(effect.to_dict()) for effect in self.effects]
        if self.cate is not None and len(self.cate) > 0:
            provenance["cate_summary"] = sanitize_provenance(
                {
                    "count": int(len(self.cate)),
                    "mean": float(self.cate.mean()),
                    "std": float(self.cate.std()),
                    "min": float(self.cate.min()),
                    "max": float(self.cate.max()),
                }
            )
        if self.diagnostics:
            merged_diag = dict(provenance.get("diagnostics", {}))
            merged_diag.update(sanitize_provenance(dict(self.diagnostics)))
            provenance["diagnostics"] = merged_diag
        return provenance

    def _display_effects(self, *, max_rows: int = 25) -> tuple[list[EffectEstimate], int]:
        items: list[EffectEstimate] = []
        if self.primary_effect is not None and self.primary_effect not in self.effects:
            items.append(self.primary_effect)
        items.extend(self.effects)
        overflow = max(0, len(items) - max_rows)
        return items[:max_rows], overflow

    def to_markdown(self, *, max_rows: int = 25) -> str:
        """Render a concise, human- and agent-parseable Markdown summary."""
        lines = [f"### Estimation Result (`{_escape_md(self.method)}`)"]
        meta_parts: list[str] = []
        if self.spec is not None:
            meta_parts.append(f"design=`{_escape_md(self.spec.design)}`")
            meta_parts.append(f"rows={len(self.spec.data):,}")
            if self.spec.schema.outcome:
                meta_parts.append(f"outcome=`{_escape_md(self.spec.schema.outcome)}`")
            if self.spec.schema.treatment:
                meta_parts.append(f"treatment=`{_escape_md(self.spec.schema.treatment)}`")
        if meta_parts:
            lines.append(" | ".join(meta_parts))
            lines.append("")

        items, overflow = self._display_effects(max_rows=max_rows)
        if items:
            uniform_pct = _uniform_ci_pct(items)
            ci_header = f"{uniform_pct}% CI" if uniform_pct is not None else "CI"
            lines.append(
                f"| Label / Estimand | Estimate | SE | {ci_header} | p-value | Status |"
            )
            lines.append("|---|---:|---:|---|---:|---|")
            for eff in items:
                label = eff.label or eff.estimand
                if eff.label and eff.label != eff.estimand:
                    label = f"{eff.label} ({eff.estimand})"
                lines.append(
                    f"| {_escape_md(label)} | {_fmt_number(eff.estimate)} | {_fmt_number(eff.se)} "
                    f"| {_ci_header_and_cell(eff, uniform_ci_pct=uniform_pct)} | {_fmt_number(eff.p_value, is_pvalue=True)} "
                    f"| `{_escape_md(eff.inference_status.value)}` |"
                )
            if overflow > 0:
                lines.append(f"\n*... and {overflow} additional effect rows.*")

        diag_items = _scalar_diagnostics(self.diagnostics)
        if diag_items:
            lines.append("")
            lines.append(
                "**Key diagnostics:** "
                + " · ".join(f"`{_escape_md(k)}`={_escape_md(v)}" for k, v in diag_items)
            )

        warnings = self.diagnostics.get("warnings")
        if isinstance(warnings, Sequence) and not isinstance(warnings, (str, bytes)) and warnings:
            lines.append("")
            lines.append("**Warnings:**")
            for warning in warnings:
                lines.append(f"- {_escape_md(warning)}")

        return "\n".join(lines)

    def _repr_markdown_(self) -> str:
        return self.to_markdown()

    def _repr_html_(self) -> str:
        items, overflow = self._display_effects(max_rows=25)
        parts = [
            '<div class="pyautocausal-result" style="font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 0.5em 0;">',
            f'<h4 style="margin: 0 0 0.35em 0;">Estimation Result: <code>{html.escape(self.method)}</code></h4>',
        ]
        if self.spec is not None:
            meta = [
                f"design=<code>{html.escape(str(self.spec.design))}</code>",
                f"rows=<b>{len(self.spec.data):,}</b>",
            ]
            if self.spec.schema.outcome:
                meta.append(f"outcome=<code>{html.escape(str(self.spec.schema.outcome))}</code>")
            if self.spec.schema.treatment:
                meta.append(
                    f"treatment=<code>{html.escape(str(self.spec.schema.treatment))}</code>"
                )
            parts.append(
                '<p style="margin: 0 0 0.5em 0; color: #555; font-size: 0.9em;">'
                + " &middot; ".join(meta)
                + "</p>"
            )

        if items:
            uniform_pct = _uniform_ci_pct(items)
            ci_header = f"{uniform_pct}% CI" if uniform_pct is not None else "CI"
            parts.append(
                '<table style="border-collapse: collapse; font-size: 0.9em;">'
                "<thead><tr>"
                '<th style="text-align:left; padding:4px 8px; border-bottom:1px solid #ccc;">Estimand</th>'
                '<th style="text-align:right; padding:4px 8px; border-bottom:1px solid #ccc;">Estimate</th>'
                '<th style="text-align:right; padding:4px 8px; border-bottom:1px solid #ccc;">SE</th>'
                f'<th style="text-align:left; padding:4px 8px; border-bottom:1px solid #ccc;">{ci_header}</th>'
                '<th style="text-align:right; padding:4px 8px; border-bottom:1px solid #ccc;">p-value</th>'
                '<th style="text-align:left; padding:4px 8px; border-bottom:1px solid #ccc;">Status</th>'
                "</tr></thead><tbody>"
            )
            for eff in items:
                label = eff.label or eff.estimand
                if eff.label and eff.label != eff.estimand:
                    label = f"{eff.label} ({eff.estimand})"
                ci_cell = _ci_header_and_cell(eff, uniform_ci_pct=uniform_pct)
                parts.append(
                    "<tr>"
                    f'<td style="padding:4px 8px; border-bottom:1px solid #eee;">{html.escape(str(label))}</td>'
                    f'<td style="text-align:right; padding:4px 8px; border-bottom:1px solid #eee;">{html.escape(_fmt_number(eff.estimate))}</td>'
                    f'<td style="text-align:right; padding:4px 8px; border-bottom:1px solid #eee;">{html.escape(_fmt_number(eff.se))}</td>'
                    f'<td style="padding:4px 8px; border-bottom:1px solid #eee;">{html.escape(ci_cell)}</td>'
                    f'<td style="text-align:right; padding:4px 8px; border-bottom:1px solid #eee;">{html.escape(_fmt_number(eff.p_value, is_pvalue=True))}</td>'
                    f'<td style="padding:4px 8px; border-bottom:1px solid #eee;"><code>{html.escape(eff.inference_status.value)}</code></td>'
                    "</tr>"
                )
            parts.append("</tbody></table>")
            if overflow > 0:
                parts.append(
                    f'<p style="font-size:0.85em; color:#666;">... and {overflow} additional effect rows.</p>'
                )

        diag_items = _scalar_diagnostics(self.diagnostics)
        if diag_items:
            diag_html = " &middot; ".join(
                f"<code>{html.escape(k)}</code>={html.escape(v)}" for k, v in diag_items
            )
            parts.append(
                f'<p style="margin:0.5em 0 0 0; font-size:0.88em;"><b>Diagnostics:</b> {diag_html}</p>'
            )

        warnings = self.diagnostics.get("warnings")
        if isinstance(warnings, Sequence) and not isinstance(warnings, (str, bytes)) and warnings:
            warn_items = "".join(f"<li>{html.escape(str(w))}</li>" for w in warnings)
            parts.append(
                f'<div style="margin-top:0.5em; color:#8a4b00; font-size:0.88em;">'
                f"<b>Warnings:</b><ul style=\"margin:0.25em 0 0 1.2em;\">{warn_items}</ul></div>"
            )

        parts.append("</div>")
        return "".join(parts)

    def __str__(self) -> str:
        return self.to_markdown()
