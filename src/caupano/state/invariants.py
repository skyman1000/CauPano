"""Validate that completion preserves the observed objects and their camera frame."""

import caupano.state.schema as schema


def frozen_observation(observed, state):
    schema.validate_graph(observed)
    schema.validate_graph(state)
    fixed = ("frame", "id", "vocabulary_sha256", "camera_geometry")
    if (
        any(state.get(k) != observed.get(k) for k in fixed)
        or state["objects"][: len(observed["objects"])] != observed["objects"]
    ):
        raise ValueError("Immutable observed objects or camera frame changed")
