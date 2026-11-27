"""JSON schema helpers and finite-number validation for model responses."""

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


def wire(v, schema):
    error = best_match(list(Draft202012Validator(schema).iter_errors(v)))
    if error:
        raise ValueError(describe_error(error))
    return require_finite(v)


def describe_error(error):
    path = "$" + "".join("[" + str(p) + "]" if isinstance(p, int) else "." + p for p in error.absolute_path)
    return path + ": " + error.message


def require_finite(v):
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
