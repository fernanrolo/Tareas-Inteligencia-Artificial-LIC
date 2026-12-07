"""Gemini escribe el siguiente turno del ciclo ReAct."""
from __future__ import annotations

import re

from google.genai import types

from app import config
from app.agent.loop import Brain, Step
from app.google_errors import call_with_retries


class GeminiBrain(Brain):
    def __init__(self, model: str | None = None) -> None:
        self.model = model or config.GEN_MODEL
        self._client = config.client()

    def next_action(self, question: str, steps: list[Step], prompt: str) -> str:
        response = call_with_retries(
            lambda: self._client.models.generate_content(
                model=self.model,
                contents=_contents(prompt, steps),
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    stop_sequences=["\nObservation:", "\nObservation"],
                ),
            ),
            operation="agente ReAct",
        )
        return _normalize(getattr(response, "text", None) or "")


def _contents(prompt: str, steps: list[Step]) -> str:
    lines = [prompt.rstrip(), ""]
    for step in steps:
        if step.thought.strip():
            lines.append(f"Thought: {step.thought}")
        if step.final_answer is not None:
            lines.append(f"Final Answer: {step.final_answer}")
            continue
        lines.append(f"Action: {step.action}")
        lines.append(f"Action Input: {step.action_input}")
        lines.append(f"Observation: {step.observation}")
    lines.append("Thought:")
    return "\n".join(lines)


def _normalize(text: str) -> str:
    blob = text.strip()
    if blob.startswith("```"):
        blob = re.sub(r"^```(?:\w+)?\s*", "", blob)
        blob = re.sub(r"\s*```$", "", blob).strip()
    if blob.casefold().startswith("final answer:"):
        blob = "Thought: Ya puedo responder con la evidencia disponible\n" + blob
    elif not blob.casefold().startswith("thought:"):
        blob = "Thought: Consulto la herramienta adecuada\n" + blob
    return blob
