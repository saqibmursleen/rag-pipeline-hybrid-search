"""One structured LLM call, one retry with the error appended, then a hard fail.

Both `sufficiency.py` and grounded `generate.py` need this shape - a JSON-schema
forced call, parsed into a pydantic model, with a bounded retry - so it lives
here rather than in either module, which would otherwise have to import from
the other. PLAN.md's Milestone 6 task 3 asks for exactly this retry contract on
the generation call ("retry once with the validation error appended; then
hard-fail with a clear error"); applying the same contract to the sufficiency
call is not scope creep, it is the same failure mode (a cheap model asked for
strict JSON occasionally emits something that does not parse) hitting a
different call site.

`extra_validate` exists because not every constraint fits inside a JSON schema.
"Every cited chunk id must be one of the ids actually shown to the model" is a
per-request fact, not a shape - the schema alone cannot forbid an invented id.
Folding that check into the same retry loop, rather than validating it
separately after `call_structured` returns, means an invented citation gets the
same "tell the model what it did wrong and let it try again" treatment as a
malformed brace, instead of being a silent second failure path.
"""

from __future__ import annotations

from typing import Callable, TypeVar

from pydantic import BaseModel, ValidationError

from src.providers.llm import LLMProvider, LLMResponse

ModelT = TypeVar("ModelT", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """The LLM's JSON still didn't validate after one retry. Not caught upstream on purpose.

    Swallowing this and falling back to some default answer would hide a
    real failure - either the model, the prompt, or the schema - behind a
    result that looks like a normal one. Better to fail the question loudly.
    """


def call_structured(
    provider: LLMProvider,
    system: str,
    user: str,
    json_schema: dict,
    model_cls: type[ModelT],
    *,
    temperature: float = 0.0,
    extra_validate: Callable[[ModelT], None] | None = None,
) -> tuple[ModelT, LLMResponse]:
    """Call, parse, validate; on failure, retry once with the error appended.

    `extra_validate` should raise `ValueError` (not assert) to report a
    constraint the schema cannot express; that error message is what gets
    appended to the retry prompt, so it needs to be readable by the model, not
    just true.
    """
    response = provider.complete_json(system, user, json_schema, temperature=temperature)
    error = _validate(response.text, model_cls, extra_validate)
    if error is None:
        return model_cls.model_validate_json(response.text), response

    retry_user = (
        f"{user}\n\n"
        "Your previous response failed validation with this error:\n"
        f"{error}\n\n"
        "Return corrected JSON that matches the schema exactly and fixes this error."
    )
    response = provider.complete_json(system, retry_user, json_schema, temperature=temperature)
    error = _validate(response.text, model_cls, extra_validate)
    if error is None:
        return model_cls.model_validate_json(response.text), response

    raise StructuredOutputError(
        f"LLM output failed validation twice; giving up. Last error: {error}"
    )


def _validate(
    text: str, model_cls: type[ModelT], extra_validate: Callable[[ModelT], None] | None
) -> str | None:
    """Return `None` on success, or a human-readable error string on failure."""
    try:
        parsed = model_cls.model_validate_json(text)
    except ValidationError as exc:
        return str(exc)
    if extra_validate is not None:
        try:
            extra_validate(parsed)
        except ValueError as exc:
            return str(exc)
    return None
