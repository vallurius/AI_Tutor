"""Interactive local visual math exploration component (updates via sliders with zero LLM calls)."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from models.tutor_models import VisualizationSpec
from services.visualization_service import VisualizationService


def render_visualization_widget(
    viz_spec: VisualizationSpec,
    viz_service: VisualizationService,
    key_prefix: str,
    allow_interactive: bool = True,
    protect_answer: str = "",
) -> None:
    """Render a validated VisualizationSpec with optional local interactive parameter sliders."""
    preset = viz_spec.interactive_preset if (allow_interactive and viz_spec.reveal_answer_safe) else None

    if preset == "linear_slope_intercept":
        defaults = viz_spec.interactive_params or {}
        st.caption("🎛️ **Interactive Explorer** *(updates locally — move sliders to see how the graph changes)*")
        c1, c2 = st.columns(2)
        with c1:
            slope = st.slider(
                "Slope (m)",
                min_value=-5.0,
                max_value=5.0,
                value=float(defaults.get("slope", 2.0)),
                step=0.5,
                key=f"{key_prefix}_lin_m",
            )
        with c2:
            intercept = st.slider(
                "y-intercept (b)",
                min_value=-6.0,
                max_value=6.0,
                value=float(defaults.get("intercept", -1.0)),
                step=0.5,
                key=f"{key_prefix}_lin_b",
            )
        fig, note = viz_service.build_interactive_linear(slope=slope, intercept=intercept)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.info(note)
        return

    if preset == "absolute_value_shift":
        defaults = viz_spec.interactive_params or {}
        st.caption("🎛️ **Interactive Explorer** *(adjust a, h, and k to explore shifts & stretch locally)*")
        c1, c2, c3 = st.columns(3)
        with c1:
            a = st.slider(
                "Stretch / Flip (a)",
                min_value=-3.0,
                max_value=3.0,
                value=float(defaults.get("a", 1.0)),
                step=0.5,
                key=f"{key_prefix}_abs_a",
            )
        with c2:
            h = st.slider(
                "Horizontal Shift (h)",
                min_value=-5.0,
                max_value=5.0,
                value=float(defaults.get("h", 2.0)),
                step=0.5,
                key=f"{key_prefix}_abs_h",
            )
        with c3:
            k = st.slider(
                "Vertical Shift (k)",
                min_value=-5.0,
                max_value=5.0,
                value=float(defaults.get("k", 1.0)),
                step=0.5,
                key=f"{key_prefix}_abs_k",
            )
        fig, note = viz_service.build_interactive_abs_value(a=a, h=h, k=k)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.info(note)
        return

    if preset == "quadratic_vertex":
        defaults = viz_spec.interactive_params or {}
        st.caption("🎛️ **Interactive Explorer** *(explore parabola vertex & opening locally)*")
        c1, c2, c3 = st.columns(3)
        with c1:
            a = st.slider(
                "Width / Direction (a)",
                min_value=-3.0,
                max_value=3.0,
                value=float(defaults.get("a", 1.0)),
                step=0.5,
                key=f"{key_prefix}_quad_a",
            )
        with c2:
            h = st.slider(
                "Horizontal Shift (h)",
                min_value=-5.0,
                max_value=5.0,
                value=float(defaults.get("h", 1.0)),
                step=0.5,
                key=f"{key_prefix}_quad_h",
            )
        with c3:
            k = st.slider(
                "Vertical Shift (k)",
                min_value=-5.0,
                max_value=5.0,
                value=float(defaults.get("k", -2.0)),
                step=0.5,
                key=f"{key_prefix}_quad_k",
            )
        fig, note = viz_service.build_interactive_quadratic(a=a, h=h, k=k)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.info(note)
        return

    if preset == "inequality_boundary":
        defaults = viz_spec.interactive_params or {}
        st.caption("🎛️ **Interactive Explorer** *(change boundary slope, intercept, or inequality sign locally)*")
        c1, c2, c3 = st.columns(3)
        with c1:
            slope = st.slider(
                "Slope (m)",
                min_value=-4.0,
                max_value=4.0,
                value=float(defaults.get("slope", 2.0)),
                step=0.5,
                key=f"{key_prefix}_ineq_m",
            )
        with c2:
            intercept = st.slider(
                "y-intercept (b)",
                min_value=-5.0,
                max_value=5.0,
                value=float(defaults.get("intercept", 1.0)),
                step=0.5,
                key=f"{key_prefix}_ineq_b",
            )
        with c3:
            op = st.selectbox(
                "Inequality Symbol",
                options=["<=", "<", ">=", ">"],
                index=0,
                key=f"{key_prefix}_ineq_op",
            )
        fig, note = viz_service.build_interactive_inequality(
            slope=slope, intercept=intercept, operator=op
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.info(note)
        return

    if preset == "transformation_explorer":
        defaults = viz_spec.interactive_params or {}
        st.caption("🎛️ **Interactive Transformation Explorer** *(updates locally with zero AI calls)*")
        tr_type = st.selectbox(
            "Transformation Type",
            options=["translation", "reflection", "rotation", "dilation"],
            format_func=lambda t: t.title(),
            key=f"{key_prefix}_tr_type",
        )
        dx, dy, axis, angle_deg, scale_f = 0.0, 0.0, "y", 90.0, 2.0
        if tr_type == "translation":
            c1, c2 = st.columns(2)
            with c1:
                dx = st.slider("Shift Right/Left (dx)", -5.0, 5.0, float(defaults.get("dx", 3.0)), 1.0, key=f"{key_prefix}_tr_dx")
            with c2:
                dy = st.slider("Shift Up/Down (dy)", -5.0, 5.0, float(defaults.get("dy", 2.0)), 1.0, key=f"{key_prefix}_tr_dy")
        elif tr_type == "reflection":
            axis = st.selectbox("Reflect Across", options=["y", "x", "y=x", "origin"], key=f"{key_prefix}_tr_ax")
        elif tr_type == "rotation":
            angle_deg = float(st.selectbox("Rotation Angle (degrees)", options=[90, 180, 270, -90], key=f"{key_prefix}_tr_ang"))
        else:
            scale_f = st.slider("Scale Factor (k)", 0.5, 3.0, 2.0, 0.5, key=f"{key_prefix}_tr_k")

        fig, note = viz_service.build_interactive_transformation(
            transform_type=tr_type,
            dx=dx,
            dy=dy,
            axis=axis,
            angle_deg=angle_deg,
            scale_factor=scale_f,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.info(note)
        return

    # Standard validated programmatic Plotly visualization
    fig = viz_service.build_figure(viz_spec, protect_answer=protect_answer)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    if viz_spec.caption:
        st.caption(viz_spec.caption)
