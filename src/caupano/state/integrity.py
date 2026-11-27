"""Frozen observation I/O and import-dependency bindings, no model initialization."""

import hashlib
import json


def digest(v):
    return hashlib.sha256(
        json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
