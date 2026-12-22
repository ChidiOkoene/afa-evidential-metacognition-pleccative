"""Shared evaluation helpers for benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np

from afa_metacog.environments import recovery_time


def summarize_agent(
    name: str,
    acc_curves: np.ndarray,
    recovery_times: Sequence[float],
    persev_errors: Sequence[float] | None = None,
    ambig_picks: Sequence[float] | None = None,
) -> Dict[str, Any]:
    """Build a JSON-serializable summary row for one agent."""
    row: Dict[str, Any] = {
        "agent": name,
        "opt_acc_pct": float(100.0 * np.mean(acc_curves)),
        "opt_acc_pct_se": float(
            100.0 * np.std(acc_curves) / max(1, np.sqrt(acc_curves.shape[0]))
        ),
        "post_flip_recovery": float(np.mean(recovery_times)),
        "post_flip_recovery_se": float(
            np.std(recovery_times) / max(1, np.sqrt(len(recovery_times)))
        ),
    }
    if persev_errors is not None:
        row["persev_errors"] = float(np.mean(persev_errors))
    if ambig_picks is not None:
        row["ambig_picks"] = float(np.mean(ambig_picks))
    return row


def collect_recoveries(
    correct_seq: np.ndarray, t_steps: int, flip_interval: int
) -> List[int]:
    out: List[int] = []
    for flip_idx in range(1, t_steps // flip_interval):
        start = flip_idx * flip_interval
        out.append(recovery_time(correct_seq, start, flip_interval))
    return out


def save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def save_csv(path: Path, rows: Sequence[Mapping[str, Any]], field_order: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(field_order)]
    for row in rows:
        lines.append(",".join(str(row.get(k, "")) for k in field_order))
    path.write_text("\n".join(lines) + "\n")


def format_table(rows: Iterable[Mapping[str, Any]], columns: Sequence[tuple]) -> str:
    """Pretty-print a markdown-ish table. columns: list of (key, header, fmt)."""
    headers = [h for _, h, _ in columns]
    widths = [max(len(h), 8) for h in headers]
    body = []
    for row in rows:
        cells = []
        for i, (key, _, fmt) in enumerate(columns):
            val = row.get(key, "")
            if isinstance(val, float):
                text = format(val, fmt)
            else:
                text = str(val)
            cells.append(text)
            widths[i] = max(widths[i], len(text))
        body.append(cells)
    head = " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep = "-+-".join("-" * widths[i] for i in range(len(headers)))
    lines = [head, sep]
    for cells in body:
        lines.append(" | ".join(cells[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines)
