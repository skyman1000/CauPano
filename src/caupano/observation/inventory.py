"""Bounded visible-inventory chunks and compact numeric rows; SCM unchanged."""

import json

from PIL import Image, ImageDraw

import caupano.observation.labels as labels
import caupano.state.schema as schema
from caupano.state.context import read_scene_config


def visible_key(obj):
    return (obj["name"].strip().lower(), tuple(obj["bbox_1000"]))


TRANSPORT_PAGE_SIZE = 8


INVENTORY_LIMIT = 64


class InventoryBudgetError(ValueError):
    """A computation limit cannot be repaired by deleting visual evidence."""


def chunk_answer(value, accepted):
    if not isinstance(value, dict) or type(value.get("done")) is not bool:
        raise ValueError("objects, evidence_description and boolean done required")
    if isinstance(value.get("objects"), list) and len(value["objects"]) > INVENTORY_LIMIT:
        raise InventoryBudgetError(
            "Visible inventory exceeded the existing 64-instance computation budget; original reply retained, no truncation"
        )
    clean = labels.answer(value)
    # Eight is a requested transport page size, not a visual validity test.
    # Every row still needs the same schema, identity and total-budget checks.
    if not clean["objects"] and not value["done"]:
        raise ValueError("An empty response must explicitly finish with done=true")
    old = {visible_key(o) for o in accepted}
    seen = set()
    for obj in clean["objects"]:
        key = visible_key(obj)
        if key in old or key in seen:
            raise ValueError("Repeated exact visible instance; do not relist accepted objects")
        seen.add(key)
    if len(accepted) + len(clean["objects"]) > INVENTORY_LIMIT:
        raise InventoryBudgetError(
            "Visible inventory exceeded the existing 64-instance computation budget; no object dropped to fit"
        )
    return dict(clean, done=value["done"])


def observe_chunked(provider, root, backend="qwen", max_tokens=8192):
    config = read_scene_config(root)
    out = root / backend / "observer2d"
    out.mkdir(parents=True, exist_ok=False)
    with Image.open(root / "input.png") as im:
        image = im.convert("RGB")
    accepted = []
    descriptions = []
    calls = 0
    rejected_nonempty_inventory = False
    transport = []
    try:
        for index in range(8):
            prompt = (
                labels.PROMPT
                + "\nINCREMENTAL VISIBLE INVENTORY: return at most EIGHT additional distinct visible instances in this response. "
                "Do not continue repetitive patterns or invent objects to fill a budget. "
                "Use a concrete ordinary noun for category, such as sofa or lamp, rather than furniture or decor. "
                "Add boolean done: true if no other identifiable visible instances remain, false if another chunk is needed. "
                "Return objects, evidence_description (one short sentence), done. Empty objects with done=true is legal. "
                "Previously accepted objects are read-only and must not be repeated. No hidden objects or surface inventory.\nACCEPTED_VISIBLE_OBJECTS: "
                + json.dumps(accepted, ensure_ascii=False)
            )
            value = None
            for attempt in range(2):
                path = out / f"chunk_{index:02d}_{attempt}.txt"
                calls += 1
                raw = None
                try:
                    raw = provider.ask(
                        image,
                        prompt,
                        path,
                        seed=3407 + index * 2 + attempt,
                        max_tokens=min(max_tokens, 2048),
                        profile="completion",
                        sample=True,
                    )
                    value = chunk_answer(raw, accepted)
                    if not accepted and not value["objects"] and rejected_nonempty_inventory:
                        raise ValueError(
                            "Contradictory empty inventory after a rejected nonempty visible-object response; no observation graph exported. Resolve the original duplicate/identity errors instead of erasing the inventory."
                        )
                    break
                except InventoryBudgetError as exc:
                    schema.write(
                        path.with_suffix(".validation.json"),
                        dict(error=str(exc), error_kind="inventory_budget", stochastic_retry=False),
                    )
                    raise
                except ValueError as exc:
                    parsed_nonempty = False
                    repeated = False
                    if isinstance(raw, dict):
                        try:
                            records = labels.answer(raw)["objects"]
                            parsed_nonempty = bool(records)
                            rejected_nonempty_inventory |= parsed_nonempty
                            keys = [visible_key(o) for o in records]
                            repeated = len(set(keys)) != len(keys) or bool(
                                set(keys) & {visible_key(o) for o in accepted}
                            )
                        except ValueError:
                            pass
                    schema.write(
                        path.with_suffix(".validation.json"),
                        dict(
                            error=str(exc),
                            error_kind="duplicate_instance" if repeated else "schema_or_incomplete_reply",
                        ),
                    )
                    if parsed_nonempty and repeated:
                        # Do not discard valid boxes because some entries were
                        # repeated. Reconcile a complete image inventory in a
                        # separate task, rather than asking for more "done".
                        from caupano.observation.reconciliation import reconcile

                        return reconcile(
                            provider, root, out, backend, image, config, accepted, raw, calls, max_tokens
                        )
                    if attempt:
                        raise
                    # Do not paste a truncated/repetitive rejected answer into
                    # the next context: the original failure repeated it verbatim.
                    prompt += (
                        "\nFORMAT CORRECTION: "
                        + str(exc)[:600]
                        + " Return a compact current chunk only, close the JSON, and explicitly set done."
                    )
                    if parsed_nonempty:
                        prompt += " Preserve the previously proposed visible instances while repairing the reported field error. Return object records, not workflow or acceptance status."
            start = len(accepted)
            count = len(value["objects"])
            transport.append(
                dict(
                    chunk=index,
                    reply_objects=count,
                    requested_page_size=TRANSPORT_PAGE_SIZE,
                    soft_page_overflow=count > TRANSPORT_PAGE_SIZE,
                    pages=[
                        dict(
                            object_indices=list(range(start + k, start + min(k + TRANSPORT_PAGE_SIZE, count)))
                        )
                        for k in range(0, count, TRANSPORT_PAGE_SIZE)
                    ],
                )
            )
            accepted += value["objects"]
            descriptions.append(value["evidence_description"])
            schema.write(
                out / "accepted_chunks.json", dict(objects=accepted, done=value["done"], chunks=index + 1)
            )
            schema.write(
                out / "transport_audit.json",
                dict(
                    responses=transport,
                    inventory_limit=INVENTORY_LIMIT,
                    instances_truncated=False,
                    extra_inference_for_page_overflow=False,
                ),
            )
            if value["done"]:
                break
        else:
            raise ValueError("Visible inventory did not finish within eight chunks; no partial G_2d exported")
        value = dict(objects=accepted, evidence_description=" ".join(dict.fromkeys(descriptions)))
        state, mapping = labels.state_from_answer(value, config, backend)
        schema.write(out / "G_2d.json", state)
        schema.write(out / "labels.json", mapping)
        schema.write(
            out / "grounding.json",
            dict(
                instances=[
                    dict(id=o["track_id"], variant=r["name"], on_floor=r["on_floor"])
                    for o, r in zip(state["objects"], accepted)
                ],
                evidence_description=value["evidence_description"],
            ),
        )
        preview = image.copy()
        draw = ImageDraw.Draw(preview)
        for o in state["objects"]:
            b = o["bbox2d_visible_xyxy_norm"]["value"]
            box = [b[0] * image.width, b[1] * image.height, b[2] * image.width, b[3] * image.height]
            draw.rectangle(box, outline="#287db5", width=2)
            draw.text(tuple(box[:2]), o["track_id"] + " " + o["description"], fill="#287db5")
        preview.save(out / "boxes2d.png")
        summary = dict(
            status="completed",
            objects=len(accepted),
            backend=backend,
            request_interface="incremental_visible_chunks_lossless_v2",
            actual_calls=calls,
            maximum_calls=16,
            chunk_output_budget=2048,
            inventory_limit_is_computational=True,
            partial_inventory_exported=False,
            transport_pages=sum(len(r["pages"]) for r in transport),
            soft_page_overflows=sum(r["soft_page_overflow"] for r in transport),
            instances_truncated=False,
            quality_verified=False,
        )
        schema.write(out / "summary.json", summary)
        return summary
    except Exception as exc:
        usage = (
            schema.read(out / "reconciliation_usage.json")
            if (out / "reconciliation_usage.json").exists()
            else dict(actual_calls=calls)
        )
        schema.write(
            out / "summary.json",
            dict(
                status="failed",
                error=type(exc).__name__ + ": " + str(exc),
                **usage,
                partial_inventory_exported=False,
            ),
        )
        raise
