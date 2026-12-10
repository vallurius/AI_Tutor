"""Interactive AI Tutor Learning Workspace view (Phase 4)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import streamlit as st

from components.tutor_message import render_tutor_message_card
from config import (
    TUTOR_SESSION_STATUS_COMPLETED,
    TUTOR_SESSION_STATUS_ON_BREAK,
    TUTOR_SESSION_STATUS_PAUSED,
    is_any_llm_configured,
)
from services.student_service import StudentService
from services.tutor_orchestrator import STAGE_LABELS, TutorOrchestrator
from views.study_break import render_study_break
from views.ui_components import (
    escape_html,
    format_display_date,
    render_ai_consent_panel,
)


def _handle_tutor_error(exc: Exception) -> None:
    """Display user-safe tutor errors (including budget/rate limits) without crashing the page."""
    err_names = {cls.__name__ for cls in type(exc).__mro__}
    if err_names & {
        "CurriculumConsentError",
        "LLMServiceError",
        "LLMSpendLimitExceededError",
        "LLMRateLimitError",
        "ValidationError",
        "ServiceError",
    }:
        st.error(str(exc))
        if "LLMSpendLimitExceededError" in err_names:
            st.info(
                "💡 You can still review all cached messages above, explore interactive graphs locally, "
                "or practice already-generated questions without extra API calls."
            )
    else:
        raise exc


def _render_topic_selector(
    student: Dict[str, Any],
    student_service: StudentService,
    orchestrator: TutorOrchestrator,
) -> None:
    """Render personalized learning entry screen: recommended topic, resumable sessions, or manual topic picker."""
    sid = int(student["id"])
    st.markdown(
        f'<div class="em-hero">'
        f'<div class="em-hero-kicker">Interactive AI Tutor • {escape_html(student["name"])} ({escape_html(student["grade_level"])})</div>'
        f'<h1>Choose Your Next Learning Session</h1>'
        f'<p class="em-hero-meta">'
        f'Learn step by step with visual graphs, worked examples, Socratic hints, and guided practice grounded in your curriculum.'
        f'</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    consent_ok = render_ai_consent_panel(student, student_service, key_prefix="tutor_entry")
    llm_ready = is_any_llm_configured() or orchestrator.tutor.llm.is_configured()
    if not llm_ready:
        st.warning(
            "⚙️ Configure `OPENAI_API_KEY` or `GROQ_API_KEY` in `.env` (or Streamlit Secrets) to start AI tutoring."
        )

    learnable_subjects = orchestrator.lesson_service.list_learnable_subjects(sid)
    if not learnable_subjects:
        st.info(
            "Upload your study materials and run **Curriculum Analysis** first so your AI Tutor can ground every lesson in your syllabus."
        )
        b1, b2 = st.columns(2)
        with b1:
            st.button(
                "📤 Upload Materials",
                type="primary",
                use_container_width=True,
                key="tutor_no_curr_upload",
                on_click=lambda: st.session_state.update({"current_page": "upload"}),
            )
        with b2:
            st.button(
                "⚡ Go to Curriculum Analysis",
                use_container_width=True,
                key="tutor_no_curr_proc",
                on_click=lambda: st.session_state.update({"current_page": "processing"}),
            )
        return

    # 1. Recommended Learning Path Card (honors diagnostic gaps, prerequisites, and resumable sessions)
    rec = orchestrator.lesson_service.get_recommended_next_topic(sid)
    if rec is not None:
        with st.container(border=True):
            rc1, rc2 = st.columns([3.4, 1.4], vertical_alignment="center")
            with rc1:
                st.markdown(
                    f'<span class="em-badge em-badge-indexed">{escape_html(rec.priority_tag)}</span> '
                    f'<span style="font-size:0.85rem;color:#64748B;">{escape_html(rec.subject)} • {escape_html(rec.unit_name)}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"### 🎯 {rec.topic_name}")
                st.caption(rec.reason)
            with rc2:
                btn_lbl = "▶ Resume Lesson" if rec.has_active_session else "🚀 Start Recommended"
                if st.button(
                    btn_lbl,
                    type="primary",
                    disabled=not (consent_ok and llm_ready),
                    use_container_width=True,
                    key="tutor_start_recommended",
                ):
                    with st.spinner(f"Preparing your lesson on {rec.topic_name}..."):
                        try:
                            res = orchestrator.start_or_resume_lesson(
                                student=student,
                                subject=rec.subject,
                                topic_id=rec.topic_id,
                            )
                            st.session_state["active_tutor_session_id"] = res["session"]["id"]
                            st.rerun()
                        except Exception as exc:
                            _handle_tutor_error(exc)

    # 2. Recent Resumable Sessions
    recent_open = [
        s
        for s in orchestrator.memory.list_sessions(sid, limit=6)
        if s["session_status"] != TUTOR_SESSION_STATUS_COMPLETED
    ]
    if recent_open:
        st.markdown("#### ⏯️ Resume a Previous Session")
        for sess in recent_open[:3]:
            with st.container(border=True):
                c1, c2 = st.columns([3.6, 1.2], vertical_alignment="center")
                with c1:
                    st.markdown(f"**{sess['topic_name']}** ({sess['subject']})")
                    st.caption(
                        f"Stage: {STAGE_LABELS.get(sess['teaching_stage'], sess['teaching_stage'])} • "
                        f"Updated {format_display_date(sess['updated_at'])}"
                    )
                with c2:
                    if st.button(
                        "Resume →",
                        key=f"tutor_resume_card_{sess['id']}",
                        use_container_width=True,
                    ):
                        orchestrator.memory.resume_session(sess["id"], sid)
                        st.session_state["active_tutor_session_id"] = sess["id"]
                        st.rerun()

    # 3. Manual Subject / Unit / Topic Picker (works even without diagnostic assessment!)
    st.markdown("#### 📘 Or Pick Any Subject & Topic to Study")
    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            chosen_subj = st.selectbox(
                "Subject",
                options=learnable_subjects,
                key=f"tutor_pick_subj_{sid}",
            )
        curr, lookup = orchestrator.lesson_service.get_topic_lookup(sid, chosen_subj)
        units = [u for u in (curr.units if curr else []) if any(not t.outside_exam_syllabus for t in u.topics)]
        unit_names = ["All Units"] + [u.name for u in units]
        with c2:
            chosen_unit = st.selectbox(
                "Unit / Chapter",
                options=unit_names,
                key=f"tutor_pick_unit_{sid}_{chosen_subj}",
            )

        filtered_topics = []
        for u in units:
            if chosen_unit == "All Units" or u.name == chosen_unit:
                for t in u.topics:
                    if not t.outside_exam_syllabus:
                        filtered_topics.append((u.name, t))

        if filtered_topics:
            topic_options = [t.topic_id for _, t in filtered_topics]
            topic_labels = {
                t.topic_id: f"{t.name} ({u_name})" for u_name, t in filtered_topics
            }
            chosen_tid = st.selectbox(
                "Topic",
                options=topic_options,
                format_func=lambda tid: topic_labels.get(tid, tid),
                key=f"tutor_pick_topic_{sid}_{chosen_subj}_{chosen_unit}",
            )
            if st.button(
                "🎓 Start Studying This Topic",
                type="primary",
                disabled=not (consent_ok and llm_ready),
                key="tutor_start_manual_btn",
            ):
                with st.spinner("Setting up your personalized lesson..."):
                    try:
                        res = orchestrator.start_or_resume_lesson(
                            student=student,
                            subject=chosen_subj,
                            topic_id=chosen_tid,
                        )
                        st.session_state["active_tutor_session_id"] = res["session"]["id"]
                        st.rerun()
                    except Exception as exc:
                        _handle_tutor_error(exc)


def render_tutor_workspace(
    student: Dict[str, Any],
    student_service: StudentService,
    orchestrator: TutorOrchestrator,
) -> None:
    """Render the complete guided Interactive AI Tutor workspace."""
    sid = int(student["id"])

    # Support 1-click launch from Dashboard, Curriculum Dashboard, or Assessment Results
    launch_subj = st.session_state.pop("tutor_launch_subject", None)
    launch_tid = st.session_state.pop("tutor_launch_topic_id", None)
    if launch_subj and launch_tid:
        if student.get("ai_consent_granted") and (is_any_llm_configured() or orchestrator.tutor.llm.is_configured()):
            with st.spinner("Loading your guided lesson..."):
                try:
                    res = orchestrator.start_or_resume_lesson(
                        student=student,
                        subject=str(launch_subj),
                        topic_id=str(launch_tid),
                    )
                    st.session_state["active_tutor_session_id"] = res["session"]["id"]
                except Exception as exc:
                    _handle_tutor_error(exc)
        else:
            st.session_state["active_tutor_session_id"] = None

    active_sess_id: Optional[int] = st.session_state.get("active_tutor_session_id")
    if active_sess_id is None:
        _render_topic_selector(student, student_service, orchestrator)
        return

    try:
        session = orchestrator.memory.get_session(int(active_sess_id), sid)
    except Exception:
        st.session_state.pop("active_tutor_session_id", None)
        _render_topic_selector(student, student_service, orchestrator)
        return

    # Route cleanly to non-blocking Study Break screen when on break
    if session["session_status"] == TUTOR_SESSION_STATUS_ON_BREAK:
        render_study_break(student, session, orchestrator.memory)
        return

    # Paused banner
    if session["session_status"] == TUTOR_SESSION_STATUS_PAUSED:
        with st.container(border=True):
            st.markdown(f"### ⏸️ Lesson Paused — {session['topic_name']}")
            st.caption("Your conversation, progress, and active question are safely saved.")
            if st.button("▶ Resume Lesson", type="primary", key="tutor_resume_paused_btn"):
                orchestrator.memory.resume_session(session["id"], sid)
                st.rerun()
        return

    # Track active study time locally
    ts_key = f"tutor_study_ts_{session['id']}"
    if ts_key not in st.session_state:
        st.session_state[ts_key] = time.time() - int(session.get("study_seconds") or 0)
    study_secs_now = int(max(0.0, time.time() - float(st.session_state[ts_key])))

    # Study break gentle nudge once student reaches configured daily study interval
    study_goal_secs = int(student.get("daily_study_duration", 45)) * 60
    if study_secs_now >= study_goal_secs and not st.session_state.get(f"tutor_brk_nudge_{session['id']}", False):
        st.info(
            f"⏱️ You've been studying for **{study_secs_now // 60} minutes**! "
            f"Consider taking your **{student.get('preferred_break_duration', 10)}-minute** study break."
        )
        st.session_state[f"tutor_brk_nudge_{session['id']}"] = True

    # Compact Distraction-Free Lesson Header
    h1, h2, h3 = st.columns([3.0, 1.1, 1.3], vertical_alignment="center")
    with h1:
        stage_lbl = STAGE_LABELS.get(session["teaching_stage"], session["teaching_stage"])
        st.markdown(
            f"**{session['subject']}** • {session['unit_name'] or 'Curriculum'} — "
            f"**{session['topic_name']}**"
        )
        st.caption(f"Stage: {stage_lbl} • Objective: {session.get('current_objective') or session['topic_name']}")
    with h2:
        mins, secs = divmod(study_secs_now, 60)
        st.markdown(
            f"<div style='text-align:right;font-weight:600;color:#475569;'>⏱️ {mins:02d}:{secs:02d}</div>",
            unsafe_allow_html=True,
        )
    with h3:
        hc1, hc2 = st.columns(2)
        with hc1:
            if st.button("⏸️ Pause", key="tutor_hdr_pause", use_container_width=True):
                orchestrator.memory.pause_session(session["id"], sid, study_seconds=study_secs_now)
                st.toast("Lesson progress saved.", icon="⏸️")
                st.rerun()
        with hc2:
            if st.button("Topics", key="tutor_hdr_switch", use_container_width=True):
                orchestrator.memory.update_state(session["id"], sid, study_seconds=study_secs_now)
                st.session_state["active_tutor_session_id"] = None
                st.rerun()

    st.progress(orchestrator.get_stage_progress(session["teaching_stage"]))

    # Chronological Conversation Feed (oldest -> newest; latest answer directly below latest question!)
    messages = orchestrator.memory.list_messages(session["id"], sid)
    for idx, msg in enumerate(messages):
        render_tutor_message_card(
            message=msg,
            viz_service=orchestrator.viz,
            is_latest=(idx == len(messages) - 1),
        )

    # Embedded Active Practice / Comprehension Question Card
    active_q: Optional[Dict[str, Any]] = session.get("active_question")
    if active_q and session["session_status"] != TUTOR_SESSION_STATUS_COMPLETED:
        q_label = (
            "✍️ Independent Practice Question"
            if active_q.get("is_independent_practice")
            else "🧠 Quick Comprehension Check"
        )
        with st.container(border=True):
            st.markdown(f"##### {q_label}")
            st.markdown(active_q["question_text"])

            qtype = active_q.get("question_type", "short_answer")
            options: List[str] = active_q.get("answer_options") or []
            ans_key = f"tutor_q_ans_{session['id']}_{active_q.get('question_id', 'q')}_{active_q.get('attempt_count', 0)}"

            if qtype in ("multiple_choice", "true_false") and options:
                chosen_ans = st.radio(
                    "Select your answer:",
                    options=options,
                    index=None,
                    key=ans_key,
                )
            elif qtype == "short_answer":
                chosen_ans = st.text_area(
                    "Your answer:",
                    height=85,
                    placeholder="Type your explanation or answer here...",
                    key=ans_key,
                )
            else:
                st.caption("Tip: fractions like `3/4`, expressions like `2x + 1`, or inequalities like `x <= -4`.")
                chosen_ans = st.text_input(
                    "Your answer:",
                    placeholder="Enter your answer...",
                    key=ans_key,
                )

            def _on_submit_practice(
                _ans_key: str = ans_key,
                _sess_id: int = session["id"],
                _secs: int = study_secs_now,
            ) -> None:
                val = st.session_state.get(_ans_key)
                if not val:
                    return
                try:
                    orchestrator.submit_practice_answer(
                        student=student,
                        session_id=_sess_id,
                        student_answer=str(val),
                    )
                    orchestrator.memory.update_state(_sess_id, sid, study_seconds=_secs)
                except Exception as exc:
                    st.session_state["tutor_pending_error"] = exc

            st.button(
                "Submit Answer",
                type="primary",
                disabled=not chosen_ans,
                key=f"tutor_submit_ans_{session['id']}",
                on_click=_on_submit_practice,
            )

    pending_err = st.session_state.pop("tutor_pending_error", None)
    if pending_err is not None:
        _handle_tutor_error(pending_err)

    # Contextual Quick Action Buttons (ONLY show relevant buttons for current stage!)
    has_active_diag = orchestrator.db.has_active_diagnostic_assessment(sid)
    ev_status = orchestrator.evidence.has_practice_evidence_to_advance(sid, session["id"])
    actions = orchestrator.get_contextual_actions(
        session=session,
        has_active_diagnostic=has_active_diag,
        ready_to_complete=ev_status["ready_to_complete"],
    )

    if actions:
        st.markdown("##### Quick Next Actions")
        action_cols = st.columns(min(len(actions), 4))
        for i, act_label in enumerate(actions):
            col = action_cols[i % len(action_cols)]
            is_primary = i == 0 and not active_q
            with col:
                if act_label == "Take a Break":
                    st.button(
                        act_label,
                        type="secondary",
                        use_container_width=True,
                        key=f"tutor_act_{session['id']}_{i}_{act_label}",
                        on_click=lambda _sid=session["id"], _secs=study_secs_now: orchestrator.memory.start_break(
                            _sid,
                            sid,
                            break_duration_minutes=int(student.get("preferred_break_duration", 10)),
                            study_seconds=_secs,
                        ),
                    )
                    continue
                if act_label == "Next Topic":
                    def _on_complete_lesson(_sid: int = session["id"], _secs: int = study_secs_now) -> None:
                        orchestrator.complete_lesson(student, _sid, study_seconds=_secs)
                        st.session_state["summary_tutor_session_id"] = _sid
                        st.session_state["current_page"] = "lesson_summary"

                    st.button(
                        act_label,
                        type="primary" if is_primary else "secondary",
                        use_container_width=True,
                        key=f"tutor_act_{session['id']}_{i}_{act_label}",
                        on_click=_on_complete_lesson,
                    )
                    continue

                if st.button(
                    act_label,
                    type="primary" if is_primary else "secondary",
                    use_container_width=True,
                    key=f"tutor_act_{session['id']}_{i}_{act_label}",
                ):
                    try:
                        orchestrator.memory.update_state(session["id"], sid, study_seconds=study_secs_now)
                        if act_label == "I Understand":
                            with st.spinner("Preparing next step..."):
                                res = orchestrator.handle_i_understand(student, session["id"])
                            if "summary" in res:
                                st.session_state["summary_tutor_session_id"] = session["id"]
                                st.session_state["current_page"] = "lesson_summary"
                            st.rerun()
                        elif act_label == "Show Me an Example":
                            with st.spinner("Creating a worked example..."):
                                orchestrator.show_worked_example(student, session["id"])
                            st.rerun()
                        elif act_label == "Show Me a Graph":
                            with st.spinner("Building visual explanation..."):
                                orchestrator.show_visual_explanation(student, session["id"])
                            st.rerun()
                        elif act_label == "Explain Again":
                            with st.spinner("Trying a fresh teaching approach..."):
                                orchestrator.reteach_with_new_strategy(student, session["id"], action="explain_again")
                            st.rerun()
                        elif act_label == "Explain More Simply":
                            with st.spinner("Simplifying the explanation..."):
                                orchestrator.reteach_with_new_strategy(student, session["id"], action="explain_simply")
                            st.rerun()
                        elif act_label == "Let Me Try":
                            need_indep = ev_status["total_attempts"] >= 1
                            with st.spinner("Preparing practice question..."):
                                orchestrator.start_practice_check(student, session["id"], independent=need_indep)
                            st.rerun()
                        elif act_label == "Give Me Another Question":
                            with st.spinner("Generating a fresh question..."):
                                orchestrator.start_practice_check(
                                    student, session["id"], independent=True, different_question=True
                                )
                            st.rerun()
                        elif act_label == "Give Me a Hint":
                            with st.spinner("Thinking of a gentle hint..."):
                                orchestrator.request_socratic_hint(student, session["id"])
                            st.rerun()
                        elif act_label == "Show Full Solution":
                            orchestrator.reveal_full_solution(student, session["id"])
                            st.rerun()
                    except Exception as exc:
                        _handle_tutor_error(exc)

    # Contextual "Ask a Question" Input (answer renders right below in chronological history!)
    if session["session_status"] != TUTOR_SESSION_STATUS_COMPLETED:
        st.markdown("")
        with st.form(key=f"tutor_ask_form_{session['id']}", clear_on_submit=True):
            q_col, btn_col = st.columns([4.2, 1.0], vertical_alignment="bottom")
            with q_col:
                student_q = st.text_input(
                    "💬 Ask your tutor a question about this lesson",
                    placeholder="e.g., Why did the inequality sign flip? Can you show me a graph? Explain another way...",
                )
            with btn_col:
                ask_submitted = st.form_submit_button(
                    "Ask",
                    type="primary",
                    use_container_width=True,
                )
            if ask_submitted and student_q.strip():
                with st.spinner("Thinking through your question..."):
                    try:
                        orchestrator.ask_contextual_question(
                            student=student,
                            session_id=session["id"],
                            question_text=student_q.strip(),
                        )
                        orchestrator.memory.update_state(session["id"], sid, study_seconds=study_secs_now)
                        st.rerun()
                    except Exception as exc:
                        _handle_tutor_error(exc)
