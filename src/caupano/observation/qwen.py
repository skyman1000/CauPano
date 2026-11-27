"""Manual, no-training Local RGB -> observed instances -> hidden world candidates."""

import json
from copy import deepcopy

import caupano.observation.graph as graph_ops
import caupano.state.schema as schema


class Qwen:
    def __init__(self, model):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(str(model), local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(model),
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
        ).eval()

    def ask(
        self,
        image,
        prompt,
        path,
        seed=0,
        sample=False,
        max_tokens=4096,
        profile="completion",
        response_format="json",
        guard_repetition=False,
        examples=None,
    ):
        # Same command can resume; never reuse a response to a changed question.
        options = (
            dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0)
            if profile in ("observer", "official")
            else dict(
                do_sample=sample, temperature=0.7 if sample else 1.0, top_p=0.9 if sample else 1.0, top_k=50
            )
        )
        settings = dict(
            prompt=prompt,
            seed=seed,
            sample=sample,
            max_tokens=max_tokens,
            profile=profile,
            generation=options,
            response_format=response_format,
            presence_penalty=1.5 if profile == "official" else 0.0,
        )
        if image is None:
            settings["text_only"] = True
        if examples is not None:
            if (
                not isinstance(examples, list)
                or len(examples) % 2
                or any(
                    not isinstance(m, dict)
                    or m.get("role") != ("user" if i % 2 == 0 else "assistant")
                    or not isinstance(m.get("content"), str)
                    for i, m in enumerate(examples)
                )
            ):
                raise ValueError("Few-shot examples must be alternating text user/assistant messages")
            settings["examples"] = deepcopy(examples)
        if guard_repetition:
            settings["guard_repetition"] = dict(
                repeated_complete_objects=3, check_every=32, comparison="complete_object_including_identity"
            )
        config_path = path.with_suffix(".request.json")
        parsed_path = path.with_suffix(".json")
        if parsed_path.exists() and schema.read(config_path) == settings:
            return schema.read(parsed_path)
        # A failed new request must not leave an old parsed answer under its new settings.
        parsed_path.unlink(missing_ok=True)
        path.with_suffix(".generation.json").unlink(missing_ok=True)
        schema.write(config_path, settings)
        messages = deepcopy(examples) if examples is not None else []
        content = [{"type": "image"}] if image is not None else []
        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = dict(text=[text], return_tensors="pt")
        if image is not None:
            inputs["images"] = [image]
        encoded = self.processor(**inputs).to(self.model.device)
        encoded.pop("token_type_ids", None)
        self.torch.manual_seed(seed)
        if profile == "official":
            from transformers import LogitsProcessorList

            options["logits_processor"] = LogitsProcessorList(
                [GeneratedPresencePenalty(encoded.input_ids.shape[1], 1.5)]
            )
        guard = None
        if guard_repetition:
            from transformers import StoppingCriteriaList

            from caupano.observation.json_generation import RepeatedJSONObjectStop

            guard = RepeatedJSONObjectStop(self.processor, encoded.input_ids.shape[1])
            options["stopping_criteria"] = StoppingCriteriaList([guard])
        with self.torch.inference_mode():
            tokens = self.model.generate(**encoded, max_new_tokens=max_tokens, **options)
        tokens = tokens[:, encoded.input_ids.shape[1] :]
        raw = self.processor.batch_decode(tokens, skip_special_tokens=True)[0]
        path.write_text(raw)
        eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        eos = eos if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos])
        ended = bool(tokens.shape[1] and int(tokens[0, -1]) in eos)
        finish = (
            "repeated_objects"
            if guard is not None and guard.triggered
            else "eos"
            if ended
            else "length"
            if tokens.shape[1] >= max_tokens
            else "stop"
        )
        schema.write(
            path.with_suffix(".generation.json"),
            dict(
                generated_tokens=tokens.shape[1],
                max_tokens=max_tokens,
                finish_reason=finish,
                ended_with_eos=ended,
            ),
        )
        if finish == "repeated_objects":
            raise ValueError(
                f"Repeated complete JSON objects; generation stopped and raw answer preserved: {path}"
            )
        if finish == "length":
            raise ValueError(
                f"Unfinished response reached token limit: {path}; inspect for repetition before changing the budget"
            )
        try:
            value = raw.strip() if response_format == "text" else graph_ops.parse_json(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON saved at {path}: {exc}") from exc
        schema.write(parsed_path, value)
        return value


class GeneratedPresencePenalty:
    """HF generate equivalent of presence penalty, applied once per generated token ID."""

    def __init__(self, prompt_length, penalty):
        self.prompt_length, self.penalty = prompt_length, penalty

    def __call__(self, input_ids, scores):
        scores = scores.clone()
        for i in range(input_ids.shape[0]):
            generated = input_ids[i, self.prompt_length :].unique()
            scores[i, generated] -= self.penalty
        return scores
