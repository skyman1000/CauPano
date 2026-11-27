"""Exact raw-label -> existing Adapter vocabulary bridge, using official MP TSV.

No guessed catch-all, label dropping, new category IDs or GT scene annotations."""

import csv
import re
from functools import lru_cache

import caupano.observation.graph as graph
import caupano.state.schema as schema
from caupano.io import RESOURCES

MAPPING = RESOURCES / "category_mapping.tsv"


def key(value):
    return re.sub(r"[\s_-]+", " ", value.strip().casefold())


@lru_cache(maxsize=1)
def official_labels():
    digest = schema.sha(MAPPING)
    vocabulary = schema.read(RESOURCES / "vocabulary.json")
    if vocabulary["category_mapping_sha256"] != digest:
        raise ValueError("Official mapping differs from the existing Adapter vocabulary binding")
    mapping = {}
    with MAPPING.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            label = key(row["raw_category"])
            mapping.setdefault(label, set()).add(int(row["mpcat40index"]))
    return mapping, digest


def category(raw):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Visible object needs a category string")
    if raw in graph.CANONICAL_CATEGORIES.values():
        return raw, None
    canonical = {key(name): name for name in graph.CANONICAL_CATEGORIES.values()}
    if key(raw) in canonical:
        return canonical[key(raw)], dict(method="canonical_label_format_normalization")
    labels, digest = official_labels()
    ids = labels.get(key(raw), set())
    if len(ids) != 1 or next(iter(ids), None) not in graph.CANONICAL_CATEGORIES:
        raise ValueError(f"No unambiguous supported official mpcat40 mapping for category {raw!r}")
    cid = next(iter(ids))
    return graph.CANONICAL_CATEGORIES[cid], dict(
        method="official_matterport_raw_category_to_mpcat40",
        source=str(MAPPING),
        source_sha256=digest,
        category_id=cid,
        note="Adapter receives the coarse category; the original raw label is metadata only",
    )
