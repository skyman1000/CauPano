"""Manual API/local execution: causal semantic world hypotheses -> fixed G_obs + new boxes."""

import caupano.state.schema as schema


def ask_valid(provider, image, prompt, path, validator, max_tokens=8192):
    for attempt in range(2):
        dest = path if not attempt else path.with_name(path.stem + "_repair.txt")
        try:
            answer = provider.ask(
                image,
                prompt,
                dest,
                max_tokens=max_tokens,
                profile="completion",
                sample=True,
                seed=3407 + attempt,
            )
            if not isinstance(answer, dict):
                raise ValueError(
                    "The top-level JSON must be an object with the named fields in the request; "
                    f"received {type(answer).__name__}. Do not return a standalone list of descriptions."
                )
            return validator(answer)
        except ValueError as exc:
            schema.write(dest.with_suffix(".validation.json"), dict(error=str(exc)))
            if attempt:
                raise
            if dest.exists():
                prompt += (
                    "\nPREVIOUS REJECTED ANSWER (for correction, not an output template):\n"
                    + dest.read_text()
                )
            prompt += "\nCORRECTION REQUIRED: The previous answer FAILED validation. Return the COMPLETE corrected JSON object, "
            prompt += "not an explanation or a partial patch. Copy every required instance ID exactly; "
            prompt += "do not repeat the rejected answer unchanged. Exact interface error: " + str(exc)
