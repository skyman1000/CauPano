"""Read MP3D semseg JSON, preserving literal invalid escapes in label strings."""

import json
import re
import warnings

LABEL = re.compile(r'"label"\s*:\s*"(?P<value>(?:[^"\\]|\\.)*)"')


def load_semseg_json(raw, source, repairs):
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    while True:
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            # Only invalid escapes inside label values are recoverable. Numeric
            # data, structure, valid escapes and malformed Unicode stay strict.
            in_label = any(m.start("value") <= exc.pos < m.end("value") for m in LABEL.finditer(text))
            if not exc.msg.startswith("Invalid \\escape") or not in_label:
                raise
            repair = dict(
                member=source,
                line=exc.lineno,
                column=exc.colno,
                escape=text[exc.pos : exc.pos + 2],
                action="preserve_literal_backslash_in_label",
            )
            repairs.append(repair)
            warnings.warn(
                f"{source}:{exc.lineno}:{exc.colno}: preserving literal label escape "
                f"{repair['escape']!r}; source ZIP unchanged",
                RuntimeWarning,
            )
            text = text[: exc.pos] + "\\" + text[exc.pos :]
