"""Non-blocking Study Break view honoring student study/break preferences without losing lesson context."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict

import streamlit as st

from services.session_memory_service import SessionMemoryService
from views.ui_components import escape_html


def _format_mm_ss(seconds: int) -> str:
    mins, secs = divmod(max(0, int(seconds)), 60)
    return f"{mins:02d}:{secs:02d}"


def _parse_iso_epoch(iso_str: str) -> float:
    if not iso_str:
        return time.time()
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return time.time()


def render_study_break(
    student: Dict[str, Any],
    session: Dict[str, Any],
    memory_service: SessionMemoryService,
) -> None:
    """Render a non-blocking break timer with Pause, Resume, Extend, and Skip/Return controls."""
    sid = int(student["id"])
    sess_id = int(session["id"])
    total_break_secs = max(60, int(session.get("break_duration_minutes") or student.get("preferred_break_duration", 10)) * 60)

    pause_flag_key = f"break_paused_{sess_id}"
    paused_rem_key = f"break_paused_rem_{sess_id}"
    start_ts_key = f"break_start_ts_{sess_id}"

    if start_ts_key not in st.session_state:
        st.session_state[start_ts_key] = _parse_iso_epoch(session.get("break_started_at", ""))

    is_paused = bool(st.session_state.get(pause_flag_key, False))
    if is_paused:
        remaining = int(st.session_state.get(paused_rem_key, total_break_secs))
    else:
        elapsed = max(0, int(time.time() - float(st.session_state[start_ts_key])))
        remaining = max(0, total_break_secs - elapsed)

    pct_done = min(1.0, max(0.0, (total_break_secs - remaining) / float(max(1, total_break_secs))))

    st.markdown(
        f'<div class="em-hero">'
        f'<div class="em-hero-kicker">Study Break • {escape_html(session["subject"])} — {escape_html(session["topic_name"])}</div>'
        f'<h1>☕ Time for a Quick Recharge</h1>'
        f'<p class="em-hero-meta">'
        f'Your exact lesson spot and active question are safely saved. Stretch, hydrate, and come back refreshed!'
        f'</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Time Remaining", _format_mm_ss(remaining), "Paused" if is_paused else "Counting down")
        c2.metric("Break Goal", f"{total_break_secs // 60} min", f"Study preference: {student.get('daily_study_duration', 45)}m")
        c3.metric("Saved Lesson", session["topic_name"], session["subject"])

        st.progress(pct_done, text="Break complete! Ready to resume whenever you are." if remaining == 0 else f"Break progress: {int(pct_done * 100)}%")

        st.markdown("")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if is_paused:
                if st.button("▶ Resume Timer", use_container_width=True, key=f"brk_resume_{sess_id}"):
                    st.session_state[pause_flag_key] = False
                    st.session_state[start_ts_key] = time.time() - (total_break_secs - remaining)
                    st.rerun()
            else:
                if st.button("⏸️ Pause Timer", use_container_width=True, key=f"brk_pause_{sess_id}"):
                    st.session_state[pause_flag_key] = True
                    st.session_state[paused_rem_key] = remaining
                    st.rerun()
        with b2:
            if st.button("➕ Extend +5 min", use_container_width=True, key=f"brk_extend_{sess_id}"):
                memory_service.extend_break(sess_id, sid, extra_minutes=5)
                if is_paused:
                    st.session_state[paused_rem_key] = remaining + 300
                st.toast("Added 5 minutes to your break.", icon="⏱️")
                st.rerun()
        with b3:
            if st.button("🔄 Refresh Timer", use_container_width=True, key=f"brk_refresh_{sess_id}"):
                st.rerun()
        with b4:
            def _on_end_break() -> None:
                memory_service.end_break(sess_id, sid)
                st.session_state.pop(pause_flag_key, None)
                st.session_state.pop(paused_rem_key, None)
                st.session_state.pop(start_ts_key, None)
                st.session_state["current_page"] = "tutor_workspace"

            st.button(
                "🎓 Return to Lesson →",
                type="primary",
                use_container_width=True,
                key=f"brk_skip_{sess_id}",
                on_click=_on_end_break,
            )
