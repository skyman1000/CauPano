"""Finite conditional structural scene programs, not independent class counts.

C is inferred by a frozen visual inverse model. Given C and frozen observation
metadata, finite group-mode mechanisms jointly select instances/variants/sizes/
hosts/relative offsets. Explicit uniform noises implement the categorical SCM.
This is a conditional hypothesis model, NOT an identified RGB likelihood model."""


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + " needs a nonempty string")
    return value.strip()
