"""Bucle ReAct: Thought → Action → Observation hasta Final Answer."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.agent.parse import parse
from app.agent.prompt import build_prompt
from app.agent.tools import Tool, run_tool


@dataclass
class Step:
    thought: str
    action: str | None = None
    action_input: str | None = None
    observation: str | None = None
    final_answer: str | None = None


@dataclass
class Trace:
    question: str
    prompt: str
    steps: list[Step] = field(default_factory=list)
    stopped: str = "max_steps"

    @property
    def answer(self) -> str | None:
        return self.steps[-1].final_answer if self.steps and self.steps[-1].final_answer is not None else None


class Brain:
    """Interfaz para un cerebro que emite turnos ReAct."""
    def next_action(self, question: str, steps: list[Step], prompt: str) -> str:  # pragma: no cover
        raise NotImplementedError


def run_react(question: str, tools: tuple[Tool, ...], brain: Brain, max_steps: int) -> Trace:
    prompt = build_prompt(question, tools)
    trace = Trace(question=question, prompt=prompt)
    for _ in range(max_steps):
        raw = brain.next_action(question, trace.steps, prompt)
        try:
            decision = parse(raw)
        except ValueError as exc:
            trace.steps.append(
                Step(
                    thought="",
                    action="Error de formato",
                    action_input="",
                    observation=f"{exc}\nDevuelve Thought + Action + Action Input, o Thought + Final Answer.",
                )
            )
            continue

        step = Step(
            thought=decision.thought,
            action=decision.action,
            action_input=decision.action_input,
            final_answer=decision.final_answer,
        )
        if decision.done:
            trace.steps.append(step)
            trace.stopped = "final"
            return trace
        step.observation = run_tool(tools, decision.action or "", decision.action_input or "")
        trace.steps.append(step)
    return trace
