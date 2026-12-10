"""Programmatic Plotly graph generator for visual and mathematical assessment questions."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
import sympy as sp

from models.assessment_models import GraphSpec
from services.math_evaluator import MathEvaluator


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").strip().lower())


class GraphService:
    """Validates GraphSpec definitions and renders clean Plotly figures safely without revealing answers."""

    def __init__(self, math_evaluator: Optional[MathEvaluator] = None) -> None:
        self.math = math_evaluator or MathEvaluator()

    def validate_graph_spec(
        self, spec: GraphSpec, correct_answer: str = ""
    ) -> Tuple[bool, List[str]]:
        """Verify that a GraphSpec is mathematically plottable and does not reveal the answer."""
        notes: List[str] = []

        if spec.graph_type == "number_line":
            if not spec.number_line_intervals and not spec.points:
                notes.append("Number line graph requires at least one interval or point.")
                return False, notes
            return True, notes

        if not spec.functions and not spec.points:
            notes.append("Graph specification must include at least one function or point.")
            return False, notes

        x_sym = sp.Symbol("x", real=True)
        x_lo, x_hi = spec.x_range
        xs = np.linspace(x_lo, x_hi, 80)

        for idx, fn in enumerate(spec.functions):
            expr = self.math.parse_safe_expression(fn.expression)
            if expr is None:
                notes.append(f"Graph function #{idx + 1} expression '{fn.expression}' could not be parsed.")
                return False, notes
            extra_syms = expr.free_symbols - {x_sym}
            if extra_syms:
                notes.append(
                    f"Graph function #{idx + 1} contains unsupported variable(s): "
                    + ", ".join(sorted(s.name for s in extra_syms))
                )
                return False, notes
            try:
                f_num = sp.lambdify(x_sym, expr, modules=["numpy"])
                ys = np.asarray(f_num(xs), dtype=float)
                if ys.ndim == 0:
                    ys = np.full_like(xs, float(ys))
                if not np.any(np.isfinite(ys)):
                    notes.append(f"Graph function #{idx + 1} has no finite points in range.")
                    return False, notes
            except Exception:
                notes.append(f"Graph function #{idx + 1} failed numeric evaluation.")
                return False, notes

        # Sanitize any accidental answer leakage in graph title or function labels
        ans_norm = _norm_text(correct_answer)
        if len(ans_norm) >= 3:
            if ans_norm in _norm_text(spec.title):
                spec.title = "Coordinate Graph"
                notes.append("Sanitized graph title to avoid revealing answer.")
            for idx, fn in enumerate(spec.functions):
                if ans_norm in _norm_text(fn.label):
                    fn.label = f"f_{idx + 1}(x)" if len(spec.functions) > 1 else "f(x)"
                    notes.append("Sanitized function label to avoid revealing answer.")

        return True, notes

    def build_figure(self, spec: GraphSpec) -> go.Figure:
        """Render a validated GraphSpec into a crisp, student-friendly Plotly figure."""
        if spec.graph_type == "number_line":
            return self._build_number_line(spec)
        return self._build_coordinate_plane(spec)

    def _build_coordinate_plane(self, spec: GraphSpec) -> go.Figure:
        x_lo, x_hi = spec.x_range
        y_lo, y_hi = spec.y_range
        x_sym = sp.Symbol("x", real=True)
        xs = np.linspace(x_lo, x_hi, 400)

        fig = go.Figure()

        for idx, fn in enumerate(spec.functions):
            expr = self.math.parse_safe_expression(fn.expression)
            if expr is None:
                continue
            f_num = sp.lambdify(x_sym, expr, modules=["numpy"])
            ys = np.asarray(f_num(xs), dtype=float)
            if ys.ndim == 0:
                ys = np.full_like(xs, float(ys))

            # Mask extreme asymptotes / out-of-bounds spikes cleanly
            y_span = max(1.0, y_hi - y_lo)
            ys = np.where(np.isfinite(ys) & (np.abs(ys) <= max(abs(y_lo), abs(y_hi)) + y_span * 2), ys, np.nan)

            line_dash = "dash" if fn.inequality in ("<", ">") else "solid"
            trace_label = fn.label or (f"f{idx + 1}(x)" if len(spec.functions) > 1 else "f(x)")

            # Shaded inequality region when inequality operator is set
            if fn.inequality in ("<", "<=", ">", ">="):
                bound_y = np.full_like(xs, y_hi if fn.inequality in (">", ">=") else y_lo)
                fig.add_trace(
                    go.Scatter(
                        x=np.concatenate([xs, xs[::-1]]),
                        y=np.concatenate([ys, bound_y[::-1]]),
                        fill="toself",
                        fillcolor="rgba(67, 56, 202, 0.16)",
                        line=dict(width=0),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=trace_label,
                    line=dict(color=fn.color or "#4338CA", width=3, dash=line_dash),
                    hovertemplate="x = %{x:.2f}<br>y = %{y:.2f}<extra></extra>",
                )
            )

        # Explicit coordinate points
        if spec.points:
            solid_pts = [p for p in spec.points if not p.hollow]
            hollow_pts = [p for p in spec.points if p.hollow]
            if solid_pts:
                fig.add_trace(
                    go.Scatter(
                        x=[p.x for p in solid_pts],
                        y=[p.y for p in solid_pts],
                        mode="markers+text" if any(p.label for p in solid_pts) else "markers",
                        text=[p.label for p in solid_pts],
                        textposition="top right",
                        marker=dict(size=10, color="#0D9488", line=dict(width=2, color="#FFFFFF")),
                        name="Points",
                        showlegend=False,
                    )
                )
            if hollow_pts:
                fig.add_trace(
                    go.Scatter(
                        x=[p.x for p in hollow_pts],
                        y=[p.y for p in hollow_pts],
                        mode="markers+text" if any(p.label for p in hollow_pts) else "markers",
                        text=[p.label for p in hollow_pts],
                        textposition="top right",
                        marker=dict(size=10, color="#FFFFFF", line=dict(width=2.5, color="#DC2626")),
                        name="Open Points",
                        showlegend=False,
                    )
                )

        fig.update_layout(
            title=dict(text=spec.title or "Coordinate Graph", font=dict(size=14, color="#0F172A")),
            xaxis=dict(
                title=spec.x_label,
                range=[x_lo, x_hi],
                zeroline=True,
                zerolinecolor="#334155",
                zerolinewidth=2,
                showgrid=True,
                gridcolor="#E2E8F0",
                dtick=max(1, int(round((x_hi - x_lo) / 10))) if (x_hi - x_lo) >= 6 else 1,
            ),
            yaxis=dict(
                title=spec.y_label,
                range=[y_lo, y_hi],
                zeroline=True,
                zerolinecolor="#334155",
                zerolinewidth=2,
                showgrid=True,
                gridcolor="#E2E8F0",
                dtick=max(1, int(round((y_hi - y_lo) / 10))) if (y_hi - y_lo) >= 6 else 1,
                scaleanchor="x",
                scaleratio=1,
            ),
            height=360,
            margin=dict(l=40, r=25, t=45, b=40),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=-0.22, x=0),
        )
        return fig

    def _build_number_line(self, spec: GraphSpec) -> go.Figure:
        x_lo, x_hi = spec.x_range
        fig = go.Figure()

        # Base number line
        fig.add_trace(
            go.Scatter(
                x=[x_lo, x_hi],
                y=[0, 0],
                mode="lines",
                line=dict(color="#334155", width=3),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        for interval in spec.number_line_intervals:
            pt = interval.point
            op = interval.operator
            is_closed = op in ("<=", ">=", "==")

            if interval.upper_point is not None:
                fig.add_trace(
                    go.Scatter(
                        x=[pt, interval.upper_point],
                        y=[0, 0],
                        mode="lines",
                        line=dict(color="#4338CA", width=7),
                        showlegend=False,
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[interval.upper_point],
                        y=[0],
                        mode="markers",
                        marker=dict(
                            size=13,
                            color="#4338CA" if interval.upper_closed else "#FFFFFF",
                            line=dict(width=3, color="#4338CA"),
                        ),
                        showlegend=False,
                    )
                )
            elif op in (">", ">="):
                fig.add_trace(
                    go.Scatter(
                        x=[pt, x_hi],
                        y=[0, 0],
                        mode="lines",
                        line=dict(color="#4338CA", width=7),
                        showlegend=False,
                    )
                )
            elif op in ("<", "<="):
                fig.add_trace(
                    go.Scatter(
                        x=[x_lo, pt],
                        y=[0, 0],
                        mode="lines",
                        line=dict(color="#4338CA", width=7),
                        showlegend=False,
                    )
                )

            fig.add_trace(
                go.Scatter(
                    x=[pt],
                    y=[0],
                    mode="markers",
                    marker=dict(
                        size=13,
                        color="#4338CA" if is_closed else "#FFFFFF",
                        line=dict(width=3, color="#4338CA"),
                    ),
                    showlegend=False,
                )
            )

        fig.update_layout(
            title=dict(text=spec.title or "Number Line", font=dict(size=14, color="#0F172A")),
            xaxis=dict(
                range=[x_lo, x_hi],
                dtick=1 if (x_hi - x_lo) <= 20 else 2,
                showgrid=True,
                gridcolor="#E2E8F0",
                zeroline=False,
            ),
            yaxis=dict(visible=False, range=[-1, 1]),
            height=170,
            margin=dict(l=30, r=30, t=40, b=35),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
        )
        return fig
