"""Reusable programmatic visual mathematics service (Plotly + SymPy, zero AI-generated images)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
import sympy as sp

from models.assessment_models import GraphFunctionSpec, GraphPointSpec, GraphSpec
from models.tutor_models import (
    AngleSpec,
    BarGraphSpec,
    FractionVisualSpec,
    PolygonSpec,
    ScatterPlotSpec,
    TransformationSpec,
    VisualizationSpec,
)
from services.graph_service import GraphService
from services.math_evaluator import MathEvaluator


def apply_2d_transformation(
    vertices: List[List[float]],
    transform_type: str,
    dx: float = 0.0,
    dy: float = 0.0,
    axis: str = "y",
    angle_deg: float = 90.0,
    scale_factor: float = 2.0,
) -> List[List[float]]:
    """Apply an exact 2D geometric transformation to polygon vertices."""
    transformed: List[List[float]] = []
    ttype = (transform_type or "translation").strip().lower()
    for pt in vertices:
        if len(pt) < 2:
            continue
        x, y = float(pt[0]), float(pt[1])
        if ttype == "translation":
            nx, ny = x + float(dx), y + float(dy)
        elif ttype == "reflection":
            ax = (axis or "y").strip().lower()
            if ax == "x":
                nx, ny = x, -y
            elif ax in ("y=x", "y = x"):
                nx, ny = y, x
            elif ax == "origin":
                nx, ny = -x, -y
            else:
                nx, ny = -x, y
        elif ttype == "rotation":
            rad = math.radians(float(angle_deg))
            cos_a = math.cos(rad)
            sin_a = math.sin(rad)
            nx = x * cos_a - y * sin_a
            ny = x * sin_a + y * cos_a
        elif ttype == "dilation":
            k = float(scale_factor)
            nx, ny = x * k, y * k
        else:
            nx, ny = x, y
        transformed.append([round(nx, 4), round(ny, 4)])
    return transformed


class VisualizationService:
    """Validates and renders rich mathematical visualizations programmatically using Plotly + SymPy."""

    def __init__(
        self,
        math_evaluator: Optional[MathEvaluator] = None,
        graph_service: Optional[GraphService] = None,
    ) -> None:
        self.math = math_evaluator or MathEvaluator()
        self.graph_service = graph_service or GraphService(math_evaluator=self.math)

    def validate_spec(
        self,
        spec: VisualizationSpec,
        protect_answer: str = "",
    ) -> Tuple[bool, List[str]]:
        """Validate mathematical expressions and parameters via SymPy before rendering."""
        issues: List[str] = []

        if spec.viz_type in ("linear", "quadratic", "absolute_value", "inequality", "function"):
            if not spec.functions and not spec.points:
                issues.append("Function visualization requires at least one expression or point.")
            for fn in spec.functions:
                expr = self.math.parse_safe_expression(fn.expression)
                if expr is None:
                    issues.append(f"Unsupported mathematical expression: '{fn.expression}'.")
                else:
                    free_names = {s.name for s in expr.free_symbols}
                    if not free_names.issubset({"x"}):
                        issues.append(
                            f"Graph expression '{fn.expression}' must use variable x only."
                        )
        elif spec.viz_type == "number_line":
            if not spec.number_line_intervals and not spec.points:
                issues.append("Number line requires at least one interval or point.")
        elif spec.viz_type == "fractions":
            if not spec.fractions:
                issues.append("Fraction visualization requires at least one fraction.")
        elif spec.viz_type == "geometry":
            if not spec.shapes or not any(len(s.vertices) >= 3 for s in spec.shapes):
                issues.append("Geometry visualization requires a shape with at least 3 vertices.")
        elif spec.viz_type == "transformation":
            if spec.transformation is None or len(spec.transformation.original_vertices) < 3:
                issues.append("Transformation requires original shape vertices (at least 3 points).")
        elif spec.viz_type == "angles":
            if spec.angle is None:
                issues.append("Angle visualization requires angle degrees.")
        elif spec.viz_type == "bar_graph":
            if (
                spec.bar_data is None
                or not spec.bar_data.categories
                or len(spec.bar_data.categories) != len(spec.bar_data.values)
            ):
                issues.append("Bar graph requires matching categories and values.")
        elif spec.viz_type == "scatter_plot":
            if (
                spec.scatter_data is None
                or not spec.scatter_data.x_values
                or len(spec.scatter_data.x_values) != len(spec.scatter_data.y_values)
            ):
                issues.append("Scatter plot requires matching x and y value lists.")

        # Protect answers from leaking inside titles/labels during independent practice
        if not spec.reveal_answer_safe and protect_answer:
            ans_clean = protect_answer.strip().lower()
            if len(ans_clean) >= 2 and ans_clean in (spec.title or "").lower():
                spec.title = "Practice Graph"
            for fn in spec.functions:
                if len(ans_clean) >= 2 and ans_clean in (fn.label or "").lower():
                    fn.label = "f(x)"

        return (len(issues) == 0, issues)

    def build_figure(
        self,
        spec: VisualizationSpec,
        protect_answer: str = "",
    ) -> go.Figure:
        """Render any validated VisualizationSpec into a clean, labeled Plotly Figure."""
        self.validate_spec(spec, protect_answer=protect_answer)

        if spec.viz_type in (
            "linear",
            "quadratic",
            "absolute_value",
            "inequality",
            "function",
            "coordinate_points",
            "number_line",
        ):
            g_type = "function" if spec.viz_type == "quadratic" else spec.viz_type
            g_spec = GraphSpec(
                graph_type=g_type,
                title=spec.title,
                x_range=spec.x_range,
                y_range=spec.y_range,
                x_label=spec.x_label,
                y_label=spec.y_label,
                functions=spec.functions,
                points=spec.points,
                number_line_intervals=spec.number_line_intervals,
            )
            return self.graph_service.build_figure(g_spec)

        if spec.viz_type == "fractions":
            return self._build_fractions(spec)
        if spec.viz_type == "geometry":
            return self._build_geometry(spec)
        if spec.viz_type == "transformation":
            return self._build_transformation(spec)
        if spec.viz_type == "angles":
            return self._build_angle(spec)
        if spec.viz_type == "bar_graph":
            return self._build_bar_graph(spec)
        if spec.viz_type == "scatter_plot":
            return self._build_scatter_plot(spec)

        return go.Figure()

    def _build_fractions(self, spec: VisualizationSpec) -> go.Figure:
        """Render clean fraction bars comparing shaded parts to the whole."""
        fracs = spec.fractions or [FractionVisualSpec(numerator=3, denominator=4, label="3/4")]
        fig = go.Figure()
        colors = ["#4338CA", "#0D9488", "#7C3AED", "#D97706"]

        for row_idx, fr in enumerate(fracs):
            denom = max(1, int(fr.denominator))
            numer = max(0, min(denom, int(fr.numerator)))
            y_base = (len(fracs) - 1 - row_idx) * 1.4
            fill_col = colors[row_idx % len(colors)]

            for seg in range(denom):
                x0 = seg / float(denom)
                x1 = (seg + 1) / float(denom)
                is_shaded = seg < numer
                fig.add_shape(
                    type="rect",
                    x0=x0,
                    x1=x1,
                    y0=y_base,
                    y1=y_base + 0.85,
                    line=dict(color="#1E293B", width=1.8),
                    fillcolor=fill_col if is_shaded else "#F1F5F9",
                    opacity=0.88 if is_shaded else 1.0,
                )

            label_txt = fr.label or f"{numer}/{denom}"
            pct = round((numer / float(denom)) * 100, 1)
            fig.add_annotation(
                x=1.03,
                y=y_base + 0.42,
                text=f"<b>{label_txt}</b> ({pct:g}%)",
                showarrow=False,
                xanchor="left",
                font=dict(size=13, color="#0F172A"),
            )

        fig.update_xaxes(range=[-0.03, 1.32], showgrid=False, zeroline=False, showticklabels=False)
        fig.update_yaxes(
            range=[-0.3, len(fracs) * 1.4 + 0.2],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
        )
        fig.update_layout(
            title=dict(text=spec.title or "Fraction Model", font=dict(size=15, color="#0F172A")),
            height=max(220, 100 * len(fracs) + 80),
            margin=dict(l=20, r=20, t=48, b=20),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
        )
        return fig

    def _build_geometry(self, spec: VisualizationSpec) -> go.Figure:
        """Render 2D geometric shapes on a labeled equal-aspect coordinate plane."""
        fig = go.Figure()
        all_x: List[float] = []
        all_y: List[float] = []
        for idx, shape in enumerate(spec.shapes):
            if len(shape.vertices) < 2:
                continue
            xs = [float(p[0]) for p in shape.vertices] + [float(shape.vertices[0][0])]
            ys = [float(p[1]) for p in shape.vertices] + [float(shape.vertices[0][1])]
            all_x.extend(xs)
            all_y.extend(ys)
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    fill="toself",
                    fillcolor="rgba(67, 56, 202, 0.14)" if idx == 0 else "rgba(13, 148, 136, 0.14)",
                    line=dict(
                        color=shape.color or "#4338CA",
                        width=2.8,
                        dash="dash" if shape.dashed else "solid",
                    ),
                    marker=dict(size=8),
                    name=shape.name or f"Shape {idx + 1}",
                )
            )

        x_lo, x_hi = spec.x_range
        y_lo, y_hi = spec.y_range
        if all_x:
            x_lo = min(x_lo, min(all_x) - 1.5)
            x_hi = max(x_hi, max(all_x) + 1.5)
        if all_y:
            y_lo = min(y_lo, min(all_y) - 1.5)
            y_hi = max(y_hi, max(all_y) + 1.5)

        fig.update_xaxes(range=[x_lo, x_hi], title_text=spec.x_label, zeroline=True, zerolinewidth=2, zerolinecolor="#334155", gridcolor="#E2E8F0", dtick=1)
        fig.update_yaxes(range=[y_lo, y_hi], title_text=spec.y_label, zeroline=True, zerolinewidth=2, zerolinecolor="#334155", gridcolor="#E2E8F0", dtick=1, scaleanchor="x", scaleratio=1)
        fig.update_layout(
            title=dict(text=spec.title or "Geometric Shape", font=dict(size=15, color="#0F172A")),
            height=380,
            margin=dict(l=45, r=25, t=48, b=45),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        )
        return fig

    def _build_transformation(self, spec: VisualizationSpec) -> go.Figure:
        """Display original shape and transformed shape together on the same coordinate plane."""
        tr = spec.transformation or TransformationSpec()
        orig = tr.original_vertices or [[1.0, 1.0], [4.0, 1.0], [2.0, 3.0]]
        moved = apply_2d_transformation(
            vertices=orig,
            transform_type=tr.transform_type,
            dx=tr.dx,
            dy=tr.dy,
            axis=tr.axis,
            angle_deg=tr.angle_deg,
            scale_factor=tr.scale_factor,
        )

        shapes = [
            PolygonSpec(name=tr.original_label or "Original Shape", vertices=orig, color="#4338CA", dashed=False),
            PolygonSpec(name=tr.transformed_label or f"After {tr.transform_type.title()}", vertices=moved, color="#0D9488", dashed=True),
        ]
        geo_spec = VisualizationSpec(
            viz_type="geometry",
            title=spec.title or f"{tr.transform_type.title()} on the Coordinate Plane",
            x_range=spec.x_range,
            y_range=spec.y_range,
            x_label=spec.x_label,
            y_label=spec.y_label,
            shapes=shapes,
        )
        fig = self._build_geometry(geo_spec)

        # Draw subtle vertex correspondence arrows for clarity
        for p1, p2 in zip(orig, moved):
            fig.add_annotation(
                x=p2[0],
                y=p2[1],
                ax=p1[0],
                ay=p1[1],
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.0,
                arrowwidth=1.4,
                arrowcolor="#94A3B8",
            )
        return fig

    def _build_angle(self, spec: VisualizationSpec) -> go.Figure:
        """Render an angle diagram with rays, arc, and degree annotation."""
        ang = spec.angle or AngleSpec(degrees=60.0, label="Angle")
        deg = float(ang.degrees)
        rad = math.radians(deg)

        fig = go.Figure()
        # Base ray along positive x-axis
        fig.add_trace(
            go.Scatter(
                x=[0, 4],
                y=[0, 0],
                mode="lines",
                line=dict(color="#334155", width=3.5),
                name="Base Ray",
                showlegend=False,
            )
        )
        # Terminal ray at angle deg
        fig.add_trace(
            go.Scatter(
                x=[0, 4 * math.cos(rad)],
                y=[0, 4 * math.sin(rad)],
                mode="lines",
                line=dict(color="#4338CA", width=3.5),
                name=f"{deg:g}° Ray",
                showlegend=False,
            )
        )
        if ang.show_supplementary:
            fig.add_trace(
                go.Scatter(
                    x=[0, -4],
                    y=[0, 0],
                    mode="lines",
                    line=dict(color="#94A3B8", width=2.5, dash="dash"),
                    showlegend=False,
                )
            )
        # Angle arc
        arc_t = np.linspace(0, rad, 60)
        arc_r = 1.2
        fig.add_trace(
            go.Scatter(
                x=arc_r * np.cos(arc_t),
                y=arc_r * np.sin(arc_t),
                mode="lines",
                line=dict(color="#0D9488", width=2.5),
                showlegend=False,
            )
        )
        mid = rad / 2.0
        fig.add_annotation(
            x=1.85 * math.cos(mid),
            y=1.85 * math.sin(mid),
            text=f"<b>{deg:g}°</b>",
            showarrow=False,
            font=dict(size=14, color="#0F172A"),
        )
        if ang.show_supplementary and 0 < deg < 180:
            supp = 180.0 - deg
            supp_mid = (rad + math.pi) / 2.0
            fig.add_annotation(
                x=2.0 * math.cos(supp_mid),
                y=2.0 * math.sin(supp_mid),
                text=f"Supplementary: <b>{supp:g}°</b>",
                showarrow=False,
                font=dict(size=12, color="#64748B"),
            )

        fig.update_xaxes(range=[-4.5, 4.5], showgrid=True, gridcolor="#F1F5F9", zeroline=False, showticklabels=False)
        fig.update_yaxes(range=[-1.2, 4.5], showgrid=True, gridcolor="#F1F5F9", zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1)
        fig.update_layout(
            title=dict(text=spec.title or f"{ang.label} ({deg:g}°)", font=dict(size=15, color="#0F172A")),
            height=330,
            margin=dict(l=20, r=20, t=48, b=20),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
        )
        return fig

    def _build_bar_graph(self, spec: VisualizationSpec) -> go.Figure:
        bd = spec.bar_data or BarGraphSpec(categories=["A", "B", "C"], values=[3, 7, 5])
        fig = go.Figure(
            go.Bar(
                x=bd.categories,
                y=bd.values,
                marker_color=bd.color or "#4338CA",
                text=[f"{v:g}" for v in bd.values],
                textposition="auto",
            )
        )
        fig.update_layout(
            title=dict(text=spec.title or "Bar Graph", font=dict(size=15, color="#0F172A")),
            xaxis_title=bd.x_label,
            yaxis_title=bd.y_label,
            height=340,
            margin=dict(l=45, r=20, t=48, b=45),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
        )
        return fig

    def _build_scatter_plot(self, spec: VisualizationSpec) -> go.Figure:
        sd = spec.scatter_data or ScatterPlotSpec(x_values=[1, 2, 3, 4], y_values=[2, 4, 5, 8], show_trendline=True)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=sd.x_values,
                y=sd.y_values,
                mode="markers",
                marker=dict(size=10, color="#4338CA"),
                name="Data Points",
            )
        )
        if sd.show_trendline and len(sd.x_values) >= 2:
            xs_arr = np.asarray(sd.x_values, dtype=float)
            ys_arr = np.asarray(sd.y_values, dtype=float)
            if np.std(xs_arr) > 0:
                slope, intercept = np.polyfit(xs_arr, ys_arr, 1)
                x_line = np.linspace(float(np.min(xs_arr)), float(np.max(xs_arr)), 50)
                fig.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=slope * x_line + intercept,
                        mode="lines",
                        line=dict(color="#0D9488", width=2.5, dash="dash"),
                        name=f"Trendline (y ≈ {slope:.2f}x + {intercept:.2f})",
                    )
                )
        fig.update_layout(
            title=dict(text=spec.title or "Scatter Plot", font=dict(size=15, color="#0F172A")),
            xaxis_title=sd.x_label,
            yaxis_title=sd.y_label,
            height=350,
            margin=dict(l=45, r=20, t=48, b=45),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
        )
        return fig

    # ------------------------------------------------------------------
    # Local Interactive Visual Builders (ZERO LLM calls!)
    # ------------------------------------------------------------------

    def build_interactive_linear(
        self, slope: float, intercept: float
    ) -> Tuple[go.Figure, str]:
        """Build interactive y = mx + b graph and dynamic parameter explanation locally."""
        expr = f"({slope})*x + ({intercept})"
        spec = VisualizationSpec(
            viz_type="linear",
            title=f"Interactive Line: y = {slope:g}x {'+' if intercept >= 0 else '-'} {abs(intercept):g}",
            functions=[GraphFunctionSpec(expression=expr, label=f"y = {slope:g}x + {intercept:g}")],
            points=[GraphPointSpec(x=0.0, y=float(intercept), label=f"y-intercept (0, {intercept:g})")],
        )
        fig = self.build_figure(spec)
        direction = (
            "rises from left to right (positive slope)"
            if slope > 0
            else ("falls from left to right (negative slope)" if slope < 0 else "is completely horizontal (zero slope)")
        )
        explanation = (
            f"With slope **m = {slope:g}**, the line {direction} — every +1 step in x changes y by **{slope:g}**. "
            f"The y-intercept **b = {intercept:g}** moves the line vertically to cross the y-axis at **(0, {intercept:g})**."
        )
        return fig, explanation

    def build_interactive_abs_value(
        self, a: float, h: float, k: float
    ) -> Tuple[go.Figure, str]:
        """Build interactive y = a|x - h| + k graph and vertex/shift explanation locally."""
        expr = f"({a})*Abs(x - ({h})) + ({k})"
        spec = VisualizationSpec(
            viz_type="absolute_value",
            title=f"Absolute Value: y = {a:g}|x {'-' if h >= 0 else '+'} {abs(h):g}| {'+' if k >= 0 else '-'} {abs(k):g}",
            functions=[GraphFunctionSpec(expression=expr, label="f(x)", color="#4338CA")],
            points=[GraphPointSpec(x=float(h), y=float(k), label=f"Vertex ({h:g}, {k:g})")],
        )
        fig = self.build_figure(spec)
        opens = "upward (V-shape)" if a > 0 else ("downward (inverted V)" if a < 0 else "flat line")
        width_desc = (
            "narrower/steeper" if abs(a) > 1 else ("wider/flatter" if 0 < abs(a) < 1 else "standard width")
        )
        explanation = (
            f"The vertex is at **({h:g}, {k:g})** — changing **h** shifts the graph horizontally and **k** shifts it vertically. "
            f"Because **a = {a:g}**, the graph opens **{opens}** with **{width_desc}**."
        )
        return fig, explanation

    def build_interactive_quadratic(
        self, a: float, h: float, k: float
    ) -> Tuple[go.Figure, str]:
        """Build interactive parabola y = a(x - h)^2 + k locally."""
        expr = f"({a})*(x - ({h}))**2 + ({k})"
        spec = VisualizationSpec(
            viz_type="quadratic",
            title=f"Parabola: y = {a:g}(x {'-' if h >= 0 else '+'} {abs(h):g})² {'+' if k >= 0 else '-'} {abs(k):g}",
            functions=[GraphFunctionSpec(expression=expr, label="f(x)", color="#7C3AED")],
            points=[GraphPointSpec(x=float(h), y=float(k), label=f"Vertex ({h:g}, {k:g})")],
        )
        fig = self.build_figure(spec)
        opens = "upward (minimum at vertex)" if a > 0 else ("downward (maximum at vertex)" if a < 0 else "flat line")
        explanation = (
            f"The parabola's vertex sits at **({h:g}, {k:g})** with axis of symmetry **x = {h:g}**. "
            f"Since **a = {a:g}**, it opens **{opens}**."
        )
        return fig, explanation

    def build_interactive_inequality(
        self, slope: float, intercept: float, operator: str
    ) -> Tuple[go.Figure, str]:
        """Build interactive shaded inequality y <op> mx + b locally."""
        op = operator if operator in ("<", "<=", ">", ">=") else "<="
        expr = f"({slope})*x + ({intercept})"
        spec = VisualizationSpec(
            viz_type="inequality",
            title=f"Inequality: y {op} {slope:g}x {'+' if intercept >= 0 else '-'} {abs(intercept):g}",
            functions=[
                GraphFunctionSpec(
                    expression=expr,
                    label=f"y {op} {slope:g}x + {intercept:g}",
                    color="#4338CA",
                    inequality=op,
                )
            ],
        )
        fig = self.build_figure(spec)
        line_kind = "solid (boundary points included)" if "=" in op else "dashed (boundary points NOT included)"
        region_kind = "above" if ">" in op else "below"
        explanation = (
            f"The boundary line is **{line_kind}** because the symbol is **{op}**. "
            f"The shaded solution region lies **{region_kind}** the line — any point (x, y) inside the shaded area makes the inequality true."
        )
        return fig, explanation

    def build_interactive_transformation(
        self,
        transform_type: str,
        dx: float = 0.0,
        dy: float = 0.0,
        axis: str = "y",
        angle_deg: float = 90.0,
        scale_factor: float = 2.0,
    ) -> Tuple[go.Figure, str]:
        """Build interactive 2D transformation visual locally."""
        tr = TransformationSpec(
            transform_type=transform_type,
            dx=dx,
            dy=dy,
            axis=axis,
            angle_deg=angle_deg,
            scale_factor=scale_factor,
        )
        spec = VisualizationSpec(
            viz_type="transformation",
            title=f"Interactive {tr.transform_type.title()}",
            transformation=tr,
        )
        fig = self.build_figure(spec)
        if tr.transform_type == "translation":
            explanation = (
                f"Every point (x, y) slides to **(x {'+' if dx >= 0 else '-'} {abs(dx):g}, y {'+' if dy >= 0 else '-'} {abs(dy):g})**. "
                "Size and orientation stay identical!"
            )
        elif tr.transform_type == "reflection":
            explanation = (
                f"Reflecting across **{axis}** flips the shape like a mirror while preserving distances and angles."
            )
        elif tr.transform_type == "rotation":
            explanation = (
                f"Rotating **{angle_deg:g}°** counterclockwise around the origin turns every vertex around (0, 0) without changing size."
            )
        else:
            explanation = (
                f"Dilation by scale factor **k = {scale_factor:g}** multiplies each coordinate by {scale_factor:g}, "
                f"{'enlarging' if abs(scale_factor) > 1 else 'shrinking'} the shape proportionally."
            )
        return fig, explanation

    @staticmethod
    def infer_default_visualization(topic_name: str, subject: str = "") -> Optional[VisualizationSpec]:
        """Provide a guaranteed local fallback VisualizationSpec when a student asks 'Show Me a Graph'."""
        lower = f"{subject} {topic_name}".lower()
        if "absolute" in lower:
            return VisualizationSpec(
                viz_type="absolute_value",
                title="Absolute Value Function: y = |x - 2| + 1",
                functions=[GraphFunctionSpec(expression="Abs(x - 2) + 1", label="f(x) = |x - 2| + 1")],
                points=[GraphPointSpec(x=2.0, y=1.0, label="Vertex (2, 1)")],
                interactive_preset="absolute_value_shift",
                interactive_params={"a": 1.0, "h": 2.0, "k": 1.0},
            )
        if "inequal" in lower:
            return VisualizationSpec(
                viz_type="inequality",
                title="Linear Inequality: y <= 2x + 1",
                functions=[GraphFunctionSpec(expression="2*x + 1", label="y <= 2x + 1", inequality="<=")],
                interactive_preset="inequality_boundary",
                interactive_params={"slope": 2.0, "intercept": 1.0},
            )
        if "quad" in lower or "parabola" in lower:
            return VisualizationSpec(
                viz_type="quadratic",
                title="Quadratic Function: y = (x - 1)² - 2",
                functions=[GraphFunctionSpec(expression="(x - 1)**2 - 2", label="f(x)")],
                points=[GraphPointSpec(x=1.0, y=-2.0, label="Vertex (1, -2)")],
                interactive_preset="quadratic_vertex",
                interactive_params={"a": 1.0, "h": 1.0, "k": -2.0},
            )
        if any(k in lower for k in ("transform", "reflect", "rotat", "translat", "dilat")):
            return VisualizationSpec(
                viz_type="transformation",
                title="Coordinate Transformation Explorer",
                transformation=TransformationSpec(transform_type="translation", dx=3.0, dy=2.0),
                interactive_preset="transformation_explorer",
                interactive_params={"dx": 3.0, "dy": 2.0},
            )
        if "fraction" in lower or "ratio" in lower:
            return VisualizationSpec(
                viz_type="fractions",
                title="Visual Fraction Comparison",
                fractions=[
                    FractionVisualSpec(numerator=1, denominator=2, label="1/2"),
                    FractionVisualSpec(numerator=2, denominator=4, label="2/4"),
                    FractionVisualSpec(numerator=3, denominator=4, label="3/4"),
                ],
            )
        if "angle" in lower or "triangle" in lower:
            return VisualizationSpec(
                viz_type="angles",
                title="Angle & Supplementary Relationship",
                angle=AngleSpec(degrees=60.0, label="60° Angle", show_supplementary=True),
            )
        if any(k in lower for k in ("linear", "slope", "equation", "intercept", "graph", "function", "math", "algebra")):
            return VisualizationSpec(
                viz_type="linear",
                title="Linear Function: y = 2x - 1",
                functions=[GraphFunctionSpec(expression="2*x - 1", label="y = 2x - 1")],
                points=[GraphPointSpec(x=0.0, y=-1.0, label="y-intercept (0, -1)")],
                interactive_preset="linear_slope_intercept",
                interactive_params={"slope": 2.0, "intercept": -1.0},
            )
        return None
