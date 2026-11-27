"""Pinned project object-label table; preserve raw nouns and review every mapping."""

from functools import lru_cache

import caupano.observation.categories as observation_categories
import caupano.state.schema as schema
from caupano.io import RESOURCES

VOCABULARY = RESOURCES / "vocabulary.json"


@lru_cache(maxsize=1)
def vocabulary():
    value = schema.read(VOCABULARY)
    if value["category_mapping_sha256"] != schema.sha(observation_categories.MAPPING):
        raise ValueError("Dataset taxonomy no longer matches the pinned official MP mapping")
    return value
