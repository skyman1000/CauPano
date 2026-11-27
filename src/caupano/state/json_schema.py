"""One functional world, program-assigned identity, one camera coordinate frame.

Groups describe functional membership, never another coordinate transform.
Polar distances are centre distances; bottom_y is a camera-Y box bottom,
not a known floor. Relations act on explicit physical parents only."""

import math

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match


def obj(p, required=None):
    return dict(
        type="object",
        properties=p,
        required=list(p if required is None else required),
        additionalProperties=False,
    )


def arr(v):
    return dict(type="array", items=v)


S = dict(type="string", minLength=1, pattern=r"\S")
N = dict(type="number")
REF = dict(type=["string", "null"])


V2 = dict(type="array", items=N, minItems=2, maxItems=2)


def wire(v, schema):
    error = best_match(list(Draft202012Validator(schema).iter_errors(v)))
    if error:
        prefix = []
        # For tagged placements/actions show the error in the selected branch,
        # rather than hiding a missing field behind "not valid under oneOf".
        while error.validator == "oneOf" and isinstance(error.instance, dict):
            tag = next((k for k in ("mode", "type") if k in error.instance), None)
            branches = [
                b
                for b in error.schema["oneOf"]
                if tag and b.get("properties", {}).get(tag, {}).get("const") == error.instance[tag]
            ]
            if len(branches) != 1:
                break
            child = best_match(list(Draft202012Validator(branches[0]).iter_errors(error.instance)))
            if child is None:
                break
            prefix += list(error.absolute_path)
            error = child
        path = "$" + "".join(
            "[" + str(p) + "]" if isinstance(p, int) else "." + p for p in prefix + list(error.absolute_path)
        )
        raise ValueError(path + ": " + error.message)

    def finite(x):
        if isinstance(x, float) and not math.isfinite(x):
            raise ValueError("Nonfinite number")
        if isinstance(x, dict):
            for q in x.values():
                finite(q)
        elif isinstance(x, list):
            for q in x:
                finite(q)

    finite(v)
    return v
