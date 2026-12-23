"""Pure-Python gene clamp parser, validator, and sample gene lookup (no torch dependency)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import anndata
import h5py
import pandas as pd

KNOCKDOWN = -math.log1p(1e4)
OVEREXPRESS = math.log1p(1e4)
MAX_SIMULATION_STEPS = 100

_KNOCKDOWN_TOKENS = ("NKD", "KD", "KNOCKDOWN")
_OVEREXPRESS_TOKENS = ("1E4", "OE", "OVEREXPRESS")
_NAMED_VALUE_TOLERANCE = 1e-6
SYMBOL_COLUMNS = ("symbol", "gene_names", "gene_symbol", "feature_name")


@dataclass(frozen=True)
class GeneClamp:
    """1 gene clamped to 1 value (in log1p units) across every cell and step."""

    gene: str
    value: float
    token: str


def parse_clamp_value(token: str) -> float:
    """Parse `NKD`, `KD`, `KNOCKDOWN`, `1e4`, `OE`, `OVEREXPRESS`, or a finite log1p float."""
    text = token.strip()
    if text.upper() in _KNOCKDOWN_TOKENS:
        return KNOCKDOWN
    if text.upper() in _OVEREXPRESS_TOKENS:
        return OVEREXPRESS
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"cannot read the clamp value {token!r}. Use NKD, 1e4 or a number.") from None
    if not math.isfinite(value):
        raise ValueError(f"a clamp value must be finite, got {token!r}")
    return value


def clamp_value_token(value: float) -> str:
    """Canonical token for a clamp value: `NKD`, `1e4`, or a finite repr without `+`."""
    if abs(value - OVEREXPRESS) < _NAMED_VALUE_TOLERANCE:
        return "1e4"
    if abs(value - KNOCKDOWN) < _NAMED_VALUE_TOLERANCE:
        return "NKD"
    return repr(float(value)).replace("e+", "e")


def parse_clamps(spec: str) -> list[GeneClamp]:
    """Parse 1 clamp set (`GENE:VALUE` terms joined by `+`). Rejects multiple sets (`,`) and duplicates."""
    if not isinstance(spec, str):
        raise ValueError("clamps must be a string")
    text = spec.strip()
    if not text:
        raise ValueError("the clamp specification is empty")
    if "," in text:
        raise ValueError("simulation takes 1 clamp set; join multiple genes with '+'")
    terms = [term.strip() for term in text.split("+") if term.strip()]
    if not terms:
        raise ValueError("the clamp specification is empty")
    out: list[GeneClamp] = []
    seen: set[str] = set()
    for term in terms:
        if ":" not in term:
            raise ValueError(f"{term!r} has no value. Write {term}:NKD, {term}:1e4 or {term}:<number>.")
        gene, raw_val = (part.strip() for part in term.split(":", 1))
        if not gene or any(ch in gene for ch in ",+:"):
            raise ValueError(f"bad gene name {gene!r}")
        if gene in seen:
            raise ValueError(f"a clamp set names a gene 2 times: {gene!r}")
        seen.add(gene)
        value = parse_clamp_value(raw_val)
        out.append(GeneClamp(gene=gene, value=value, token=clamp_value_token(value)))
    return out


def format_clamps(clamps: Sequence[GeneClamp]) -> str:
    """Serialize parsed gene clamps into canonical `GENE:TOKEN+...` form."""
    return "+".join(f"{c.gene}:{c.token}" for c in clamps)


def sample_genes(sample_h5ad: Path, gene_key: str = "index") -> list[dict[str, str | None]]:
    """List `{id, symbol}` for every gene of a stored sample using `gene_key`."""
    with h5py.File(sample_h5ad, "r") as handle:
        var = anndata.io.read_elem(handle["var"])
    if gene_key == "index":
        ids = [str(v) for v in var.index]
    elif gene_key in var.columns:
        ids = [str(v) for v in var[gene_key]]
    else:
        raise ValueError(f"var has no column {gene_key!r}")

    sym_col = next((col for col in SYMBOL_COLUMNS if col in var.columns and col != gene_key), None)
    if sym_col is None:
        return [{"id": gid, "symbol": None} for gid in ids]
    symbols = [None if pd.isna(v) else str(v) for v in var[sym_col].tolist()]
    return [{"id": gid, "symbol": (sym or None)} for gid, sym in zip(ids, symbols, strict=True)]


def resolve_clamps_for_sample(sample_h5ad: Path, gene_key: str, spec: str) -> tuple[str, list[dict]]:
    """Validate and resolve a clamp spec against a sample's genes (matching IDs or unique symbols).

    Returns `(canonical_spec_with_ids, [{"id", "symbol", "value", "token"}, ...])`.
    """
    parsed = parse_clamps(spec)
    genes = sample_genes(sample_h5ad, gene_key)
    id_to_sym: dict[str, str | None] = {g["id"]: g["symbol"] for g in genes}
    sym_to_ids: dict[str, list[str]] = {}
    for g in genes:
        if g["symbol"]:
            sym_to_ids.setdefault(g["symbol"], []).append(g["id"])

    resolved_clamps: list[GeneClamp] = []
    details: list[dict] = []
    seen_ids: set[str] = set()
    for clamp in parsed:
        if clamp.gene in id_to_sym:
            resolved_id = clamp.gene
        elif clamp.gene in sym_to_ids:
            matches = sym_to_ids[clamp.gene]
            if len(matches) > 1:
                raise ValueError(
                    f"gene symbol {clamp.gene!r} matches {len(matches)} genes in this sample; use the gene ID"
                )
            resolved_id = matches[0]
        else:
            raise ValueError(f"gene {clamp.gene!r} is not in this sample")
        if resolved_id in seen_ids:
            raise ValueError(f"a clamp set names a gene 2 times: {resolved_id!r}")
        seen_ids.add(resolved_id)
        resolved_clamps.append(GeneClamp(gene=resolved_id, value=clamp.value, token=clamp.token))
        details.append(
            {
                "id": resolved_id,
                "symbol": id_to_sym[resolved_id],
                "value": clamp.value,
                "token": clamp.token,
            }
        )
    return format_clamps(resolved_clamps), details
