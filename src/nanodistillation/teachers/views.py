"""What the teacher is shown. The student always sees the plain prompt; the methods differ in what is added for the
teacher. The default templates are those of Hugging Face TRL's SDFT and SDPO trainers (TRL 1.20), so that a dataset
prepared for one works with the other.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass


def is_conversational(prompt) -> bool:
    return isinstance(prompt, list) and len(prompt) > 0 and isinstance(prompt[0], dict)


def _rewrite(prompt, write):
    """Apply `write(text) -> text` to a text prompt, or to the last user message of a list of chat messages."""
    if not is_conversational(prompt):
        return write(prompt)
    messages = copy.deepcopy(prompt)
    for message in reversed(messages):
        if message.get("role") == "user":
            message["content"] = write(message["content"])
            return messages
    messages.append({"role": "user", "content": write("")})
    return messages


@dataclass
class SameContext:
    """The teacher sees exactly what the student sees: on-policy distillation from another model."""

    def teacher_prompt(self, row: dict, **_):
        return row["prompt"]


@dataclass
class PrivilegedContext:
    """The teacher also sees something the student does not: a demonstration, a solution, a hint (SDFT, OPSD).
    A row without that column gets no teacher prompt and is left out of the loss."""

    template: str = "{prompt}\n\n{privileged_context}"
    column: str = "privileged_context"

    def teacher_prompt(self, row: dict, **_):
        extra = row.get(self.column)
        if extra is None or extra == "":
            return None
        return _rewrite(row["prompt"], lambda text: self.template.format(prompt=text, privileged_context=extra))


@dataclass
class Reprompt:
    """The teacher sees a successful earlier attempt and, optionally, feedback from the environment (SDPO).
    Without either, there is no teacher prompt and the sample is left out of the distillation loss."""

    template: str = "{prompt}{solution}{feedback}\n\nCorrectly solve the original question.\n"
    solution_template: str = "\nCorrect solution:\n\n{successful_previous_attempt}\n\n"
    feedback_template: str = "\nThe following is feedback from your unsuccessful earlier attempt:\n\n{feedback_raw}\n\n"
    feedback_column: str | None = "privileged_context"
    feedback_only_without_solution: bool = False

    def teacher_prompt(self, row: dict, solution: str | None = None, **_):
        feedback = row.get(self.feedback_column) if self.feedback_column else None
        if solution is not None and self.feedback_only_without_solution:
            feedback = None
        if solution is None and not feedback:
            return None
        solution_text = (
            self.solution_template.format(successful_previous_attempt=solution) if solution is not None else ""
        )
        feedback_text = self.feedback_template.format(feedback_raw=feedback) if feedback else ""
        return _rewrite(
            row["prompt"],
            lambda text: self.template.format(prompt=text, solution=solution_text, feedback=feedback_text),
        )
