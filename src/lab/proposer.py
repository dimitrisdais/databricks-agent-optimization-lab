"""GEPA instruction proposer with optional reflection guidance and research memory.

Plugged into DSPy 3.0.4's `dspy.GEPA(instruction_proposer=...)` hook. It reuses GEPA 0.0.17's own
`InstructionProposalSignature` (prompt rendering and output extraction) and calls the reflection model the way DSPy's
default path does (`reflection_lm(prompt)[0]`). With no guidance and no memory the prompt is byte-identical to
GEPA's default (`parity_check`). Every call is recorded: prompt, output, finish reason, tokens, outcome.

Reliability rule (all arms): an output cut off at the token cap, or an empty instruction, raises `ProposalFailed`;
GEPA logs the exception and skips the iteration instead of spending metric calls on it.
"""

DEFAULT_PARAGRAPH = ("Read all the assistant responses and the corresponding feedback. Identify all niche and domain "
                     "specific factual information about the task and include it in the instruction, as a lot of it "
                     "may not be available to the assistant in the future. The assistant may have utilized a "
                     "generalizable strategy to solve the task, if so, include that in the instruction as well.")
TASK_ANCHOR = "Your task is to write a new instruction for the assistant."
MEMORY_SLOT = "<research_memory>"


class ProposalFailed(RuntimeError):
    pass


def default_signature():
    from gepa.strategies.instruction_proposal import InstructionProposalSignature
    return InstructionProposalSignature


def build_template(generalisation: str | None = None, compactness: str | None = None, memory: bool = False) -> str:
    """GEPA's default template with the documented paragraph replaced and/or a memory slot added."""
    template = default_signature().prompt_template
    if template.count(DEFAULT_PARAGRAPH) != 1 or template.count(TASK_ANCHOR) != 1:
        raise RuntimeError("GEPA's default reflection template differs from 0.0.17; guidance cannot be applied.")
    if compactness and not generalisation:
        raise ValueError("compactness guidance is added after the generalisation paragraph")
    if generalisation:
        paragraph = generalisation.strip() + (f"\n\n{compactness.strip()}" if compactness else "")
        template = template.replace(DEFAULT_PARAGRAPH, paragraph)
    if memory:
        template = template.replace(TASK_ANCHOR, f"{MEMORY_SLOT}\n\n{TASK_ANCHOR}")
    return template


def _finish_and_usage(entry: dict) -> tuple[str | None, dict]:
    finish = None
    try:
        finish = entry["response"].choices[0].finish_reason
    except Exception:
        pass
    usage = entry.get("usage") or {}
    return finish, {"prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0)}


class GuidedProposer:
    """`memory` (a research_memory.SessionMemory) records every proposal in all arms; its records are injected into
    the prompt only when the template has the memory slot (arm M)."""

    def __init__(self, reflection_lm, template: str, tracker, memory=None, min_chars: int = 200):
        self.lm, self.template, self.tracker, self.memory, self.min_chars = reflection_lm, template, tracker, memory, min_chars
        self.inject = MEMORY_SLOT in template
        if self.inject and memory is None:
            raise ValueError("the template has a memory slot but no memory was given")
        self.calls: list[dict] = []

    def render(self, current_instruction: str, dataset_with_feedback: list, memory_text: str | None = None) -> str:
        template = self.template if memory_text is None else self.template.replace(MEMORY_SLOT, memory_text)
        signature = type("GuidedProposalSignature", (default_signature(),), {"prompt_template": template})
        return signature.prompt_renderer({"current_instruction_doc": current_instruction,
                                          "dataset_with_feedback": dataset_with_feedback})

    def __call__(self, candidate: dict, reflective_dataset: dict, components_to_update: list) -> dict:
        new_texts = {}
        for name in components_to_update:
            current = candidate[name]
            iteration = self.tracker.current
            parent_index = self.tracker.iterations.get(iteration, {}).get("parent_index")
            memory_text, memory_ids = self.memory.block(current) if self.inject else (None, [])
            prompt = self.render(current, reflective_dataset[name], memory_text)
            n_before = len(self.lm.history)
            raw = self.lm(prompt)[0].strip()
            entry = self.lm.history[-1] if len(self.lm.history) > n_before else {}
            finish, usage = _finish_and_usage(entry)
            text = default_signature().output_extractor(raw)["new_instruction"] or ""
            failed = None
            if finish == "length":
                failed = "output cut off at the token cap"
            elif len(text.strip()) < self.min_chars:
                failed = f"instruction shorter than {self.min_chars} characters"
            self.calls.append({"iteration": iteration, "component": name, "parent_index": parent_index,
                               "parent_chars": len(current), "prompt_chars": len(prompt), "output_chars": len(raw),
                               "proposal_chars": len(text), "finish_reason": finish, **usage,
                               "memory_ids": memory_ids, "failed": failed, "prompt": prompt, "output": raw})
            if self.memory:
                self.memory.add_proposal(current, None if failed else text, failed)
            if failed:
                raise ProposalFailed(f"Iteration {iteration}: {failed}")
            new_texts[name] = text
        return new_texts


def parity_check() -> str:
    """No network. The unmodified proposer renders exactly GEPA's default prompt; the guided template differs from
    the default only in the documented paragraph."""
    signature = default_signature()
    sample = [{"Inputs": {"question": "What is 2+2?", "tables": ["<table></table>"]},
               "Generated Outputs": {"reasoning": "2+2=4", "answer": "5"},
               "Feedback": "Incorrect. Accepted reference(s): 4."}]
    expected = signature.prompt_renderer({"current_instruction_doc": "CURRENT", "dataset_with_feedback": sample})
    ours = GuidedProposer(None, build_template(), tracker=None).render("CURRENT", sample)
    assert ours == expected, "unmodified proposer prompt differs from GEPA's default"
    guided = build_template(generalisation="NEW PARAGRAPH")
    assert guided == signature.prompt_template.replace(DEFAULT_PARAGRAPH, "NEW PARAGRAPH")
    return "proposer parity check passed"
