"""Deterministic CPU drawing from final predicted fields; no GT or image edits."""


def value(obj, key):
    field = obj.get(key)
    if isinstance(field, dict):
        return field.get("value") if field.get("valid", True) else None
    return field
