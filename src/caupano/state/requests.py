"""Record, validate and replay semantic requests for world completion."""

import hashlib
import json

from caupano.observation.provider import image_bytes
from caupano.state import atomic, compat, integrity
from caupano.state import schema as files
from caupano.state.backend import InvalidAnswer

PROTOCOL = "caupano.completion.requests.v1"


def replay_options(trace):
    responses = trace["accepted_model_responses"]
    earlier_full_trace = (
        trace.get("kind") == compat.COMPLETION_METHOD
        and trace.get("compiled_world_review", {}).get("status") != compat.PARTIAL_REPLAY_STATUS
        and "regional_expansion" in responses
    )
    if trace.get("request_log") is not None or earlier_full_trace:
        names = {
            "V": "local_scoped_visual_evidence",
            "F": "functional_world_program",
            "free_plan": "early_open_360_plan",
            "C0": "fallback_primary_groups",
            "V_recovery": "recover_original_evidence",
        }
        answers = {stage: responses[key] for key, stage in names.items() if responses.get(key) is not None}
        answers.update(
            {
                f"open_expansion_{region}": value
                for region, value in responses.get("regional_expansion", {}).items()
            }
        )
        if trace.get("request_log") is None:
            return dict(unsigned=answers)
        return dict(
            recorded={
                stage: entry if "error" in entry else dict(entry, value=answers[stage])
                for stage, entry in trace["request_log"].items()
            }
        )
    if not {"V", "F", "C0", "free_plan"} <= responses.keys():
        raise ValueError("A partial replay requires V, F, C0 and the open plan")
    return dict(answers=responses, replay=True)


class RequestLog:
    """Validate model replies and record enough information for offline replay."""

    def __init__(self, backend, calls, *, recorded=None, unsigned=None):
        self.backend = backend
        self.calls = calls
        self.recorded = recorded
        self.unsigned = unsigned
        self.results = {}

    def ask(self, stage, question, packet, schema, validate, image, seed):
        prompt = question + "\nOUTPUT_JSON_SCHEMA:\n" + json.dumps(schema, ensure_ascii=False)
        prompt += "\nINPUTS_JSON:\n" + json.dumps(packet, ensure_ascii=False, allow_nan=False)
        payload = dict(
            protocol=PROTOCOL,
            stage=stage,
            prompt=prompt,
            seed=seed,
            image_sha256=hashlib.sha256(image_bytes(image)).hexdigest(),
        )
        signature = integrity.digest(payload)
        if self.recorded is not None:
            record = self.recorded.get(stage)
            if record is None or record["request"] != signature:
                raise ValueError(f"Trace request differs for stage {stage}")
            self.results[stage] = record
            if "error" in record:
                raise InvalidAnswer(record["error"])
            if integrity.digest(record["value"]) != record["value_sha256"]:
                raise ValueError(f"Trace answer changed for stage {stage}")
            return validate(record["value"]), record["value"]
        if self.unsigned is not None:
            if stage not in self.unsigned:
                raise ValueError(f"The supplied trace has no accepted reply for stage {stage}")
            value = self.unsigned[stage]
            record = dict(request=signature, value=value, value_sha256=integrity.digest(value))
            self.results[stage] = record
            return validate(value), value

        checkpoint = self.calls / (stage + ".accepted.json")
        if checkpoint.exists():
            saved = files.read(checkpoint)
            old_signature = integrity.digest(dict(payload, protocol=compat.REQUEST_PROTOCOL))
            if (
                saved["request"] not in (signature, old_signature)
                or integrity.digest(saved["value"]) != saved["value_sha256"]
            ):
                raise ValueError(f"Changed accepted checkpoint: {checkpoint}")
            self.results[stage] = dict(saved, request=signature)
            return validate(saved["value"]), saved["value"]

        directory = self.calls / stage
        index = 1
        while (directory / f"{index:03}").exists():
            index += 1
        detail = ""
        for attempt in (index, index + 1):
            folder = directory / f"{attempt:03}"
            folder.mkdir(parents=True)
            actual_seed = (seed + attempt - 1) % (2**32)
            print(json.dumps(dict(stage=stage, attempt=attempt, seed=actual_seed)), flush=True)
            try:
                value = self.backend.ask(
                    image,
                    detail + prompt,
                    folder / "response.txt",
                    seed=actual_seed,
                    max_tokens=2304 if stage == "functional_world_program" else 4096,
                    schema=schema,
                )
                parsed = validate(value)
            except (ValueError, KeyError, TypeError) as exc:
                atomic.atomic_write(folder / "validation.json", dict(error=str(exc)))
                if attempt != index:
                    error = f"{stage}: {exc}"
                    self.results[stage] = dict(request=signature, error=error)
                    raise InvalidAnswer(error) from exc
                detail = f"Correct the output format for this scene. Last issue: {exc}\n"
            else:
                record = dict(
                    request=signature, value=value, value_sha256=integrity.digest(value), seed=actual_seed
                )
                atomic.atomic_write(checkpoint, record)
                self.results[stage] = record
                return parsed, value
