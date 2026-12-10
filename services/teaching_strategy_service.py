"""Adaptive teaching strategy selection and non-repetitive strategy rotation service."""

from __future__ import annotations

from typing import Dict, List, Sequence

from config import TEACHING_STRATEGIES


class TeachingStrategyService:
    """Chooses and rotates teaching strategies so struggling students always get a fresh approach."""

    _PREFERENCE_MAP: Dict[str, str] = {
        "visual explanations": "Visual explanation",
        "step-by-step explanations": "Step-by-step explanation",
        "real-world examples": "Real-world example",
        "practice-based learning": "Practice-based learning",
    }

    _RETEACH_ROTATION: List[str] = [
        "Simplified explanation",
        "Real-world example",
        "Visual explanation",
        "Analogy",
        "Worked example",
        "Guided problem-solving",
        "Step-by-step explanation",
    ]

    def select_initial_strategy(
        self,
        learning_preferences: Sequence[str],
        difficulty_level: str = "Intermediate",
    ) -> str:
        """Pick an ideal opening teaching strategy aligned with student learning preferences."""
        for pref in learning_preferences or []:
            mapped = self._PREFERENCE_MAP.get(str(pref).strip().lower())
            if mapped:
                return mapped
        if (difficulty_level or "").strip().lower() == "beginner":
            return "Simplified explanation"
        return "Step-by-step explanation"

    def select_next_strategy(
        self,
        attempted_strategies: Sequence[str],
        requested_action: str = "explain_again",
        learning_preferences: Sequence[str] = (),
    ) -> str:
        """Select a DIFFERENT teaching strategy whenever the student asks for another explanation."""
        action = (requested_action or "explain_again").strip().lower()
        attempted_norm = {str(s).strip().lower() for s in attempted_strategies}
        last_used = str(attempted_strategies[-1]).strip().lower() if attempted_strategies else ""

        # Explicit user requests still map cleanly
        explicit_map = {
            "explain_simply": "Simplified explanation",
            "show_example": "Worked example",
            "show_graph": "Visual explanation",
            "give_hint": "Guided problem-solving",
            "practice": "Practice-based learning",
        }
        if action in explicit_map:
            chosen = explicit_map[action]
            if chosen.lower() != last_used or action in ("show_graph", "give_hint", "show_example"):
                return chosen

        # Otherwise rotate through untried approaches so we never repeat the same style
        candidates: List[str] = []
        for pref in learning_preferences or []:
            mapped = self._PREFERENCE_MAP.get(str(pref).strip().lower())
            if mapped and mapped not in candidates:
                candidates.append(mapped)
        for strat in self._RETEACH_ROTATION:
            if strat not in candidates:
                candidates.append(strat)
        for strat in TEACHING_STRATEGIES:
            if strat not in candidates:
                candidates.append(strat)

        # Prefer a strategy not yet attempted in this session
        for strat in candidates:
            if strat.lower() not in attempted_norm:
                return strat

        # All strategies tried at least once: pick any strategy different from the immediately prior one
        for strat in candidates:
            if strat.lower() != last_used:
                return strat

        return "Analogy"

    @staticmethod
    def get_strategy_instruction(strategy: str) -> str:
        """Return concrete pedagogical instructions for the chosen teaching strategy."""
        guides = {
            "Step-by-step explanation": (
                "Break the idea into 3-4 crisp, numbered logical steps using plain grade-appropriate language."
            ),
            "Visual explanation": (
                "Center the explanation around a clear visual mental model and include a validated VisualizationSpec "
                "(graph, number line, shape, or transformation) with an interactive_preset when appropriate."
            ),
            "Real-world example": (
                "Anchor the concept in a relatable everyday student scenario (distance, sports, savings, temperature, recipes) "
                "before connecting back to the mathematical notation."
            ),
            "Analogy": (
                "Use a vivid, intuitive analogy (e.g., distance from home for absolute value, a balanced scale for equations) "
                "to make the core rule click immediately."
            ),
            "Worked example": (
                "Walk through ONE fresh, concrete worked example step by step, explaining WHY each step works."
            ),
            "Guided problem-solving": (
                "Use Socratic questioning: break the problem into one small sub-step, give a gentle hint, "
                "and invite the student to try the next step without revealing the final answer."
            ),
            "Simplified explanation": (
                "Strip away jargon and explain the single core idea in ultra-simple, encouraging everyday words "
                "using the smallest, friendliest numbers possible."
            ),
            "Practice-based learning": (
                "Briefly reinforce the key rule in 2 sentences and present a focused hands-on practice problem."
            ),
        }
        return guides.get(strategy, guides["Step-by-step explanation"])
