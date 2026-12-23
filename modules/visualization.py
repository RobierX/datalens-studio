"""Interactive Plotly visualization builder, chart suggestions, and static PNG/HTML export."""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from utils.column_detection import classify_columns
from utils.helpers import CHART_COLORS, PALETTE, multiselect_counts, safe_numeric_series, truncate_label

MAX_SCATTER_POINTS = 5000


def _apply_plotly_theme(fig: go.Figure, title: str = "", x_label: str = "", y_label: str = "") -> go.Figure:
    """Apply consistent polished visual styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=PALETTE["slate_dark"], family="Inter, sans-serif"), x=0.01),
        template="plotly_white",
        font=dict(family="Inter, Arial, sans-serif", size=12, color=PALETTE["slate"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        colorway=CHART_COLORS,
        margin=dict(l=48, r=24, t=56, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5, font=dict(size=11)),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
    )
    if x_label:
        fig.update_xaxes(title_text=x_label, gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    else:
        fig.update_xaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    if y_label:
        fig.update_yaxes(title_text=y_label, gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    else:
        fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    return fig


def suggest_charts(df: pd.DataFrame, x_col: Optional[str], y_col: Optional[str] = None) -> List[str]:
    """Recommend best chart types dynamically based on the selected columns' data types."""
    if not x_col or x_col not in df.columns:
        return ["Bar Chart", "Histogram", "Correlation Heatmap"]
    cols = [x_col] + ([y_col] if (y_col and y_col != "(None)" and y_col in df.columns) else [])
    prof = classify_columns(df[cols])
    tx = prof[x_col]["group"]
    if len(cols) == 1:
        if tx == "numerical":
            return ["Histogram", "Box Plot"]
        if tx == "datetime":
            return ["Line Chart", "Histogram"]
        return ["Bar Chart", "Pie Chart"]
    ty = prof[cols[1]]["group"]
    if tx == "numerical" and ty == "numerical":
        return ["Scatter Plot", "Line Chart", "Correlation Heatmap"]
    if tx == "datetime" and ty == "numerical":
        return ["Line Chart", "Bar Chart", "Scatter Plot"]
    if (tx in ("categorical", "boolean", "multiselect") and ty == "numerical") or (
        ty in ("categorical", "boolean", "multiselect") and tx == "numerical"
    ):
        return ["Bar Chart", "Box Plot"]
    return ["Bar Chart", "Pie Chart"]


def build_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
    agg_func: str = "mean",
    top_n: int = 15,
    bins: int = 30,
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    orientation: str = "v",
    hole: float = 0.4,
    corr_cols: Optional[List[str]] = None,
    corr_method: str = "pearson",
    split_multiselect: bool = False,
) -> Tuple[Optional[go.Figure], Optional[str]]:
    """
    Create an interactive Plotly chart dynamically from user selections.
    Returns (figure, error_message).
    """
    if df is None or df.empty:
        return None, "Cannot generate chart: dataset is empty after filtering."

    color_use = color_col if (color_col and color_col != "(None)" and color_col in df.columns) else None
    y_use = y_col if (y_col and y_col != "(None)" and y_col in df.columns) else None

    try:
        if chart_type == "Correlation Heatmap":
            prof = classify_columns(df)
            target_cols = corr_cols or [c for c, info in prof.items() if info["group"] == "numerical"]
            target_cols = [c for c in target_cols if c in df.columns]
            if len(target_cols) < 2:
                return None, "Correlation Heatmap requires at least 2 numerical columns."
            num_df = pd.DataFrame({c: safe_numeric_series(df[c]) for c in target_cols})
            valid_cols = [c for c in num_df.columns if num_df[c].dropna().nunique() > 1]
            if len(valid_cols) < 2:
                return None, "Need at least 2 non-constant numerical columns."
            corr = num_df[valid_cols].corr(method=corr_method.lower()).round(2)
            fig = go.Figure(
                data=go.Heatmap(
                    z=corr.values,
                    x=list(corr.columns),
                    y=list(corr.index),
                    colorscale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    text=corr.values,
                    texttemplate="%{text:.2f}",
                    textfont=dict(size=11),
                    colorbar=dict(title=corr_method.title()),
                )
            )
            _apply_plotly_theme(fig, title=title or f"Correlation Heatmap ({corr_method.title()})")
            fig.update_layout(height=max(420, 52 * len(valid_cols) + 120))
            return fig, None

        if not x_col or x_col not in df.columns:
            return None, "Please select a valid X column."

        if chart_type == "Histogram":
            num_s = safe_numeric_series(df[x_col])
            if num_s.notna().sum() == 0:
                return None, f"Histogram requires a numerical column; '{x_col}' has no valid numeric values."
            plot_df = pd.DataFrame({x_col: num_s})
            if color_use and color_use != x_col:
                top_cats = df[color_use].astype("string").str.strip().value_counts().head(6).index
                plot_df[color_use] = df[color_use].astype("string").str.strip()
                plot_df = plot_df[plot_df[color_use].isin(top_cats)]
            plot_df = plot_df.dropna(subset=[x_col])
            fig = px.histogram(
                plot_df,
                x=x_col,
                color=color_use if (color_use and color_use != x_col) else None,
                nbins=bins,
                marginal="box",
                color_discrete_sequence=CHART_COLORS,
                opacity=0.85,
            )
            _apply_plotly_theme(
                fig,
                title=title or f"Distribution of {x_col}",
                x_label=x_label or x_col,
                y_label=y_label or "Count",
            )
            return fig, None

        if chart_type == "Bar Chart":
            if y_use is None:
                if split_multiselect:
                    mc = multiselect_counts(df[x_col]).head(top_n)
                    if mc.empty:
                        return None, f"No valid multi-select values in '{x_col}'."
                    plot_df = mc.rename(columns={"Item": x_col, "Count": "Count"})
                else:
                    vc = df[x_col].dropna().astype(str).str.strip().value_counts().head(top_n)
                    if vc.empty:
                        return None, f"Column '{x_col}' has no valid values."
                    plot_df = pd.DataFrame({x_col: vc.index.astype(str), "Count": vc.values.astype(int)})
                plot_df["_label"] = plot_df[x_col].map(lambda v: truncate_label(v, 38))
                if orientation == "h":
                    plot_df = plot_df.iloc[::-1]
                    fig = px.bar(plot_df, x="Count", y="_label", orientation="h", text="Count", color_discrete_sequence=[PALETTE["primary"]])
                    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
                    _apply_plotly_theme(fig, title=title or f"Top {len(plot_df)} {x_col}", x_label=x_label or "Count", y_label=y_label or x_col)
                else:
                    fig = px.bar(plot_df, x="_label", y="Count", text="Count", color_discrete_sequence=[PALETTE["primary"]])
                    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
                    _apply_plotly_theme(fig, title=title or f"Top {len(plot_df)} {x_col}", x_label=x_label or x_col, y_label=y_label or "Count")
                    fig.update_xaxes(tickangle=-30)
                return fig, None
            else:
                num_y = safe_numeric_series(df[y_use])
                if num_y.notna().sum() == 0:
                    return None, f"Y column '{y_use}' must contain numeric values for aggregation."
                tmp = pd.DataFrame({x_col: df[x_col].astype("string").str.strip(), y_use: num_y})
                if color_use and color_use not in (x_col, y_use):
                    top_g = tmp[x_col].value_counts().head(top_n).index
                    top_c = df[color_use].astype("string").str.strip().value_counts().head(5).index
                    tmp[color_use] = df[color_use].astype("string").str.strip()
                    tmp = tmp[tmp[x_col].isin(top_g) & tmp[color_use].isin(top_c)].dropna()
                    grouped = tmp.groupby([x_col, color_use], observed=True)[y_use].agg(agg_func.lower()).reset_index()
                    grouped["_label"] = grouped[x_col].map(lambda v: truncate_label(v, 30))
                    fig = px.bar(
                        grouped,
                        x="_label" if orientation == "v" else y_use,
                        y=y_use if orientation == "v" else "_label",
                        color=color_use,
                        barmode="group",
                        orientation=orientation,
                        color_discrete_sequence=CHART_COLORS,
                    )
                else:
                    tmp = tmp.dropna()
                    grouped = tmp.groupby(x_col, observed=True)[y_use].agg(agg_func.lower()).reset_index()
                    grouped = grouped.sort_values(y_use, ascending=False).head(top_n)
                    grouped["_label"] = grouped[x_col].map(lambda v: truncate_label(v, 36))
                    if orientation == "h":
                        grouped = grouped.iloc[::-1]
                        fig = px.bar(grouped, x=y_use, y="_label", orientation="h", color_discrete_sequence=[PALETTE["secondary"]])
                    else:
                        fig = px.bar(grouped, x="_label", y=y_use, color_discrete_sequence=[PALETTE["secondary"]])
                        fig.update_xaxes(tickangle=-30)
                default_title = f"{agg_func.title()} of {y_use} by {x_col}"
                _apply_plotly_theme(
                    fig,
                    title=title or default_title,
                    x_label=x_label or (x_col if orientation == "v" else f"{agg_func.title()} {y_use}"),
                    y_label=y_label or (f"{agg_func.title()} {y_use}" if orientation == "v" else x_col),
                )
                return fig, None

        if chart_type == "Pie Chart":
            if split_multiselect:
                mc = multiselect_counts(df[x_col]).head(top_n)
                if mc.empty:
                    return None, f"No valid multi-select values in '{x_col}'."
                pie_df = mc.rename(columns={"Item": "Label", "Count": "Value"})
            else:
                vc = df[x_col].dropna().astype(str).str.strip().value_counts()
                if vc.empty:
                    return None, f"Column '{x_col}' has no valid values."
                top_vc = vc.head(top_n)
                other_sum = int(vc.iloc[top_n:].sum()) if len(vc) > top_n else 0
                labels = list(top_vc.index.astype(str))
                values = list(top_vc.values.astype(int))
                if other_sum > 0:
                    labels.append("Other")
                    values.append(other_sum)
                pie_df = pd.DataFrame({"Label": labels, "Value": values})
            pie_df["ShortLabel"] = pie_df["Label"].map(lambda v: truncate_label(v, 36))
            fig = px.pie(
                pie_df,
                names="ShortLabel",
                values="Value",
                hole=hole,
                color_discrete_sequence=CHART_COLORS,
            )
            fig.update_traces(textposition="inside", textinfo="percent")
            _apply_plotly_theme(fig, title=title or f"Composition of {x_col}")
            return fig, None

        if chart_type == "Box Plot":
            if y_use is None:
                num_s = safe_numeric_series(df[x_col]).dropna()
                if num_s.empty:
                    return None, f"Box Plot requires numerical values; '{x_col}' has none."
                fig = px.box(pd.DataFrame({x_col: num_s}), y=x_col, color_discrete_sequence=[PALETTE["primary"]])
                _apply_plotly_theme(fig, title=title or f"Box Plot of {x_col}", y_label=y_label or x_col)
                return fig, None
            num_y = safe_numeric_series(df[y_use])
            if num_y.notna().sum() == 0:
                return None, f"Y column '{y_use}' must contain numerical values for a Box Plot."
            top_x = df[x_col].astype("string").str.strip().value_counts().head(top_n).index
            tmp = pd.DataFrame({x_col: df[x_col].astype("string").str.strip(), y_use: num_y})
            tmp = tmp[tmp[x_col].isin(top_x)].dropna()
            tmp["_label"] = tmp[x_col].map(lambda v: truncate_label(v, 28))
            fig = px.box(tmp, x="_label", y=y_use, color="_label", color_discrete_sequence=CHART_COLORS)
            fig.update_layout(showlegend=False)
            _apply_plotly_theme(fig, title=title or f"{y_use} Distribution by {x_col}", x_label=x_label or x_col, y_label=y_label or y_use)
            fig.update_xaxes(tickangle=-25)
            return fig, None

        if chart_type == "Scatter Plot":
            if y_use is None:
                return None, "Scatter Plot requires both X and Y numerical columns."
            nx = safe_numeric_series(df[x_col])
            ny = safe_numeric_series(df[y_use])
            tmp = pd.DataFrame({x_col: nx, y_use: ny})
            if color_use and color_use not in (x_col, y_use):
                tmp[color_use] = df[color_use].astype("string").str.strip()
                top_c = tmp[color_use].value_counts().head(8).index
                tmp = tmp[tmp[color_use].isin(top_c)]
            tmp = tmp.dropna(subset=[x_col, y_use])
            if tmp.empty:
                return None, "No valid numeric pairs found for the selected X and Y columns."
            if len(tmp) > MAX_SCATTER_POINTS:
                tmp = tmp.sample(n=MAX_SCATTER_POINTS, random_state=42)
            fig = px.scatter(
                tmp,
                x=x_col,
                y=y_use,
                color=color_use if (color_use and color_use not in (x_col, y_use)) else None,
                opacity=0.65,
                color_discrete_sequence=CHART_COLORS,
            )
            _apply_plotly_theme(fig, title=title or f"{y_use} vs. {x_col}", x_label=x_label or x_col, y_label=y_label or y_use)
            return fig, None

        if chart_type == "Line Chart":
            if y_use is None:
                return None, "Line Chart requires both X and Y columns."
            ny = safe_numeric_series(df[y_use])
            if ny.notna().sum() == 0:
                return None, f"Y column '{y_use}' must be numerical."
            # Try datetime X first, else numeric X, else categorical X
            dt_x = pd.to_datetime(df[x_col], errors="coerce", format="mixed")
            if dt_x.notna().mean() >= 0.7:
                tmp = pd.DataFrame({x_col: dt_x, y_use: ny}).dropna()
                tmp[x_col] = tmp[x_col].dt.to_period("M").dt.to_timestamp()
                grouped = tmp.groupby(x_col, observed=True)[y_use].agg(agg_func.lower()).reset_index().sort_values(x_col)
            else:
                nx = safe_numeric_series(df[x_col])
                if nx.notna().mean() >= 0.7:
                    tmp = pd.DataFrame({x_col: nx, y_use: ny}).dropna()
                    grouped = tmp.groupby(x_col, observed=True)[y_use].agg(agg_func.lower()).reset_index().sort_values(x_col)
                else:
                    tmp = pd.DataFrame({x_col: df[x_col].astype("string").str.strip(), y_use: ny}).dropna()
                    top_x = tmp[x_col].value_counts().head(top_n).index
                    grouped = tmp[tmp[x_col].isin(top_x)].groupby(x_col, observed=True)[y_use].agg(agg_func.lower()).reset_index()
            fig = px.line(grouped, x=x_col, y=y_use, markers=True, color_discrete_sequence=[PALETTE["primary"]])
            _apply_plotly_theme(
                fig,
                title=title or f"{agg_func.title()} {y_use} over {x_col}",
                x_label=x_label or x_col,
                y_label=y_label or f"{agg_func.title()} {y_use}",
            )
            return fig, None

        return None, f"Unsupported chart type: {chart_type}"
    except Exception as exc:
        return None, f"Chart generation failed: {exc}"


def export_plotly_html(fig: go.Figure) -> bytes:
    """Export an interactive Plotly figure to standalone HTML bytes."""
    return fig.to_html(full_html=True, include_plotlyjs="cdn").encode("utf-8")


def export_chart_png(
    df: pd.DataFrame,
    chart_type: str,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    agg_func: str = "mean",
    top_n: int = 12,
    bins: int = 30,
    title: Optional[str] = None,
    corr_cols: Optional[List[str]] = None,
    corr_method: str = "pearson",
    split_multiselect: bool = False,
) -> bytes:
    """
    Generate a crisp high-DPI PNG image using Matplotlib/Seaborn (reliable offline
    export without requiring headless Chrome/Kaleido).
    """
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    fig.patch.set_facecolor("white")
    try:
        if chart_type == "Correlation Heatmap":
            prof = classify_columns(df)
            target_cols = corr_cols or [c for c, i in prof.items() if i["group"] == "numerical"]
            num_df = pd.DataFrame({c: safe_numeric_series(df[c]) for c in target_cols if c in df.columns})
            corr = num_df.corr(method=corr_method.lower())
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": 0.8})
            ax.set_title(title or f"Correlation Heatmap ({corr_method.title()})", fontsize=13, fontweight="bold", pad=12)
        elif chart_type == "Histogram" and x_col:
            s = safe_numeric_series(df[x_col]).dropna()
            ax.hist(s, bins=bins, color=PALETTE["primary"], alpha=0.82, edgecolor="white")
            ax.set_title(title or f"Distribution of {x_col}", fontsize=13, fontweight="bold")
            ax.set_xlabel(x_col)
            ax.set_ylabel("Count")
        elif chart_type == "Bar Chart" and x_col:
            if y_col and y_col != "(None)" and y_col in df.columns:
                tmp = pd.DataFrame({x_col: df[x_col].astype("string").str.strip(), y_col: safe_numeric_series(df[y_col])}).dropna()
                grp = tmp.groupby(x_col, observed=True)[y_col].agg(agg_func.lower()).sort_values(ascending=False).head(top_n)
                labels = [truncate_label(str(k), 32) for k in grp.index][::-1]
                vals = grp.values[::-1]
                ax.barh(labels, vals, color=PALETTE["secondary"])
                ax.set_xlabel(f"{agg_func.title()} {y_col}")
                ax.set_title(title or f"{agg_func.title()} of {y_col} by {x_col}", fontsize=13, fontweight="bold")
            else:
                if split_multiselect:
                    mc = multiselect_counts(df[x_col]).head(top_n)
                    labels = [truncate_label(str(k), 32) for k in mc["Item"]][::-1]
                    vals = mc["Count"].values[::-1]
                else:
                    vc = df[x_col].dropna().astype(str).str.strip().value_counts().head(top_n)
                    labels = [truncate_label(str(k), 32) for k in vc.index][::-1]
                    vals = vc.values[::-1]
                ax.barh(labels, vals, color=PALETTE["primary"])
                ax.set_xlabel("Count")
                ax.set_title(title or f"Top {len(labels)} {x_col}", fontsize=13, fontweight="bold")
        elif chart_type == "Pie Chart" and x_col:
            vc = df[x_col].dropna().astype(str).str.strip().value_counts().head(8)
            labels = [truncate_label(str(k), 25) for k in vc.index]
            ax.pie(vc.values, labels=labels, autopct="%1.1f%%", colors=CHART_COLORS[: len(vc)], startangle=140)
            ax.set_title(title or f"Composition of {x_col}", fontsize=13, fontweight="bold")
        elif chart_type == "Box Plot" and x_col:
            if y_col and y_col != "(None)" and y_col in df.columns:
                top_x = df[x_col].astype("string").str.strip().value_counts().head(8).index
                tmp = pd.DataFrame({x_col: df[x_col].astype("string").str.strip(), y_col: safe_numeric_series(df[y_col])})
                tmp = tmp[tmp[x_col].isin(top_x)].dropna()
                tmp["_lbl"] = tmp[x_col].map(lambda v: truncate_label(v, 22))
                sns.boxplot(data=tmp, x="_lbl", y=y_col, ax=ax, palette=CHART_COLORS[: len(top_x)], hue="_lbl", legend=False)
                ax.tick_params(axis="x", rotation=25)
                ax.set_title(title or f"{y_col} by {x_col}", fontsize=13, fontweight="bold")
            else:
                s = safe_numeric_series(df[x_col]).dropna()
                ax.boxplot(s, vert=True)
                ax.set_title(title or f"Box Plot of {x_col}", fontsize=13, fontweight="bold")
        elif chart_type == "Scatter Plot" and x_col and y_col:
            tmp = pd.DataFrame({x_col: safe_numeric_series(df[x_col]), y_col: safe_numeric_series(df[y_col])}).dropna()
            if len(tmp) > MAX_SCATTER_POINTS:
                tmp = tmp.sample(MAX_SCATTER_POINTS, random_state=42)
            ax.scatter(tmp[x_col], tmp[y_col], alpha=0.45, s=18, color=PALETTE["primary"])
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title(title or f"{y_col} vs {x_col}", fontsize=13, fontweight="bold")
        elif chart_type == "Line Chart" and x_col and y_col:
            tmp = pd.DataFrame({x_col: safe_numeric_series(df[x_col]), y_col: safe_numeric_series(df[y_col])}).dropna()
            if len(tmp) > 5:
                grp = tmp.groupby(x_col, observed=True)[y_col].agg(agg_func.lower()).sort_index()
                ax.plot(grp.index, grp.values, marker="o", color=PALETTE["primary"], linewidth=2)
            ax.set_xlabel(x_col)
            ax.set_ylabel(f"{agg_func.title()} {y_col}")
            ax.set_title(title or f"{agg_func.title()} {y_col} over {x_col}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
        buf.seek(0)
        return buf.getvalue()
    finally:
        plt.close(fig)


def make_matplotlib_hbar_png(labels: List[str], values: List[float], title: str, xlabel: str = "Count", color: str = "#2563EB") -> bytes:
    """Quick clean horizontal bar PNG for PDF embedding."""
    fig, ax = plt.subplots(figsize=(7.6, max(2.8, 0.34 * len(labels) + 1.1)), dpi=140)
    fig.patch.set_facecolor("white")
    sns.set_theme(style="whitegrid")
    clean_lbls = [truncate_label(str(l), 40) for l in labels][::-1]
    vals = list(values)[::-1]
    ax.barh(clean_lbls, vals, color=color, edgecolor="none", height=0.68)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", color=PALETTE["slate_dark"], pad=8)
    ax.set_xlabel(xlabel, fontsize=9, color=PALETTE["slate"])
    ax.tick_params(axis="both", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
