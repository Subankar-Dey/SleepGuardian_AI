"""Plotly views for real posture results only."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import config as cfg


COLORS = {
    "Supine": "#38BDF8",
    "Left Side": "#8B5CF6",
    "Right Side": "#2DD4BF",
    "Unclassified": "#64748B",
}


def _is_dark() -> bool:
    return st.session_state.get("sg_theme", "Dark") == "Dark"


def _layout(figure: go.Figure, height: int = 290) -> go.Figure:
    color = "#F5F8FC" if _is_dark() else "#172033"
    muted = "#91A3B8" if _is_dark() else "#64748B"
    figure.update_layout(
        template="plotly_dark" if _is_dark() else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": color, "size": 12},
        height=height,
        margin={"l": 12, "r": 12, "t": 16, "b": 12},
        legend={"orientation": "h", "y": -0.18, "x": 0, "font": {"color": muted}},
        hoverlabel={"bgcolor": "#101D2E" if _is_dark() else "#FFFFFF", "font": {"color": color}},
    )
    figure.update_xaxes(showgrid=False, zeroline=False, color=muted)
    figure.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,.12)", zeroline=False, color=muted)
    return figure


def posture_distribution(frames: pd.DataFrame) -> tuple[go.Figure | None, pd.DataFrame]:
    """Build a posture distribution from frame records, including unknowns."""
    if frames is None or frames.empty:
        return None, pd.DataFrame(columns=["Posture", "Samples", "Share"])
    column = "confirmed_posture" if "confirmed_posture" in frames.columns else "posture"
    if column not in frames.columns:
        return None, pd.DataFrame(columns=["Posture", "Samples", "Share"])
    observed = frames[column].fillna("Unclassified")
    count_map = observed.value_counts().to_dict()
    labels = [label for label in cfg.POSTURE_CLASSES if count_map.get(label, 0)]
    unknown_count = int(count_map.get("Unclassified", 0))
    labels += sorted(str(label) for label in count_map if label not in (*cfg.POSTURE_CLASSES, "Unclassified"))
    if unknown_count:
        labels.append("Unclassified")
    if not labels:
        return None, pd.DataFrame(columns=["Posture", "Samples", "Share"])
    counts = [int(count_map[label]) for label in labels]
    total = sum(counts)
    table = pd.DataFrame({"Posture": labels, "Samples": counts, "Share": [value / total for value in counts]})
    figure = go.Figure(
        go.Pie(
            labels=labels,
            values=counts,
            hole=0.68,
            sort=False,
            direction="clockwise",
            marker={"colors": [COLORS.get(label, COLORS["Unclassified"]) for label in labels], "line": {"color": "rgba(0,0,0,0)", "width": 0}},
            textinfo="none",
            hovertemplate="%{label}<br>%{value} samples · %{percent}<extra></extra>",
        )
    )
    figure.update_layout(annotations=[{"text": f"{total}<br><span style='font-size:11px'>samples</span>", "x": 0.5, "y": 0.5, "showarrow": False, "font": {"size": 18}}])
    _layout(figure, 250)
    return figure, table


def posture_timeline(frames: pd.DataFrame) -> go.Figure | None:
    """Plot sampled posture observations with actual source timestamps."""
    if frames is None or frames.empty or "timestamp" not in frames.columns:
        return None
    column = "confirmed_posture" if "confirmed_posture" in frames.columns else "posture"
    if column not in frames.columns:
        return None
    positions = {"Supine": 2, "Left Side": 1, "Right Side": 0}
    plot = frames.loc[frames[column].isin(positions)].copy()
    if plot.empty:
        return None
    colors = [COLORS[label] for label in plot[column]]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=plot["timestamp"],
            y=plot[column].map(positions),
            mode="lines+markers",
            name="Posture observations",
            line={"shape": "hv", "width": 2, "color": "#5AA9E6"},
            marker={"size": 7, "color": colors, "line": {"width": 1, "color": "#0B1120"}},
            customdata=plot[column],
            hovertemplate="%{x:.2f} s<br>%{customdata}<extra></extra>",
        )
    )
    figure.update_yaxes(tickmode="array", tickvals=[0, 1, 2], ticktext=["Right Side", "Left Side", "Supine"], range=[-0.5, 2.5], title=None)
    figure.update_xaxes(title="Video time (seconds)")
    return _layout(figure, 275)


def duration_by_posture(periods: pd.DataFrame) -> pd.DataFrame:
    """Sum observed posture-period durations without extrapolating gaps."""
    columns = ["Posture", "Observed duration (s)"]
    if periods is None or periods.empty or not {"posture", "duration_seconds"}.issubset(periods.columns):
        return pd.DataFrame(columns=columns)
    valid = periods.dropna(subset=["posture"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=columns)
    values = valid.groupby("posture", dropna=False)["duration_seconds"].sum().sort_values(ascending=False)
    return pd.DataFrame({"Posture": values.index.astype(str), "Observed duration (s)": values.values})
