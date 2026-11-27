"""Qwen request recording, schema validation, and functional layout prompts."""

import hashlib
import io
import json

from PIL import Image

import caupano.observation.provider as provider
import caupano.state.atomic as atomic
import caupano.state.decoding as decoding
import caupano.state.integrity as integrity


class InvalidAnswer(ValueError):
    """The response could not be used, but the request and raw answer are retained."""


def parse_answer(raw):
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise InvalidAnswer("JSON contains duplicate keys")
        return result

    def reject_non_finite(value):
        raise InvalidAnswer(f"{value} is not a finite JSON number")

    text = raw.strip()
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text.removeprefix("```json\n").removesuffix("\n```")
    try:
        result = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_non_finite)
    except json.JSONDecodeError as exc:
        raise InvalidAnswer(f"Expected a complete JSON object: {exc.msg}") from exc
    if not isinstance(result, dict):
        raise InvalidAnswer("Expected exactly one JSON object")
    return result


class LocalJSON:
    def __init__(self, model):
        self.model_path = str(model)
        self.engine = None

    def ask(self, image, prompt, path, *, seed, max_tokens, schema):
        from transformers import LogitsProcessorList

        from caupano.observation.qwen import GeneratedPresencePenalty, Qwen

        data = provider.image_bytes(image)
        atomic.atomic_write(
            path.with_suffix(".request.json"),
            dict(
                prompt=prompt,
                system_prompt=provider.SYSTEM_PROMPT,
                seed=seed,
                max_tokens=max_tokens,
                model=self.model_path,
                decoder="json",
                decoding=decoding.DECODING,
                grammar_applied=False,
                schema_sha256=integrity.digest(schema),
                canonical_image_sha256=hashlib.sha256(data).hexdigest(),
            ),
        )
        if self.engine is None:
            self.engine = Qwen(self.model_path)
        engine = self.engine
        messages = [
            dict(role="system", content=provider.SYSTEM_PROMPT),
            dict(role="user", content=[dict(type="image"), dict(type="text", text=prompt)]),
        ]
        text = engine.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        with Image.open(io.BytesIO(data)) as decoded:
            encoded = engine.processor(text=[text], images=[decoded.convert("RGB")], return_tensors="pt")
        encoded = encoded.to(engine.model.device)
        encoded.pop("token_type_ids", None)
        prompt_length = encoded.input_ids.shape[1]
        processors = LogitsProcessorList([GeneratedPresencePenalty(prompt_length, decoding.PRESENCE_PENALTY)])
        engine.torch.manual_seed(seed)
        with engine.torch.inference_mode():
            tokens = engine.model.generate(
                **encoded, max_new_tokens=max_tokens, logits_processor=processors, **decoding.SAMPLING
            )
        generated = tokens[:, prompt_length:]
        raw = engine.processor.batch_decode(generated, skip_special_tokens=True)[0]
        path.write_text(raw)
        eos = engine.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos])
        ended = bool(generated.shape[1] and int(generated[0, -1]) in eos)
        finish = "eos" if ended else "length" if generated.shape[1] >= max_tokens else "stop"
        atomic.atomic_write(
            path.with_suffix(".generation.json"),
            dict(generated_tokens=generated.shape[1], finish_reason=finish),
        )
        if finish == "length":
            raise InvalidAnswer("The model reached its output budget before ending the answer")
        value = parse_answer(raw)
        atomic.atomic_write(path.with_suffix(".json"), value)
        return value
