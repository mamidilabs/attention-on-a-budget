"""
The instruction-tuning prompt template, shared by fine-tuning and inference.

Instruction tuning works by reformatting every (instruction, response) pair into
a single consistent template, then training the model to produce the response
part. After enough examples, the model learns the pattern: "when I see text in
this shape ending at '### Response:', I should write an answer."

The template MUST be identical at training and inference time -- the model keys
off these exact marker strings. We keep it short because a small model has a
limited context window.

    ### Instruction:
    <what to do>

    ### Input:            <- only included when there is extra context
    <optional context>

    ### Response:
    <the answer>          <- followed by the end-of-text token
"""


def build_prompt(instruction, input_text=""):
    """The part the model READS (everything up to where its answer begins)."""
    instruction = instruction.strip()
    input_text = (input_text or "").strip()
    if input_text:
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            f"### Response:\n"
        )
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def build_example(instruction, output, input_text=""):
    """
    The full training string = prompt + response.

    Returns (prompt, response) separately so the trainer knows the boundary: it
    will MASK the prompt (don't learn to predict it) and only train on the
    response, so the model learns to *answer*, not to echo the question.
    """
    prompt = build_prompt(instruction, input_text)
    response = output.strip()
    return prompt, response
