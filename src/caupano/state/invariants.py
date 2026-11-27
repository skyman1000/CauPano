"""Contracts for an observation-anchored, deterministic constructed SCM.

F is abducted once, then fixed as the root value. V(F,B), R(F,V,B),
X(V,R,B) are replaceable mechanisms. B is fixed evidence/context, not a
claim that an image causes a room's use. No learned causal identification."""

import caupano.state.schema as schema


def frozen_observation(observed, state):
    schema.validate_graph(observed)
    schema.validate_graph(state)
    fixed = ("schema_version", "frame", "id", "vocabulary_sha256", "camera_geometry")
    if (
        any(state.get(k) != observed.get(k) for k in fixed)
        or state["objects"][: len(observed["objects"])] != observed["objects"]
    ):
        raise ValueError("Immutable observed objects or camera frame changed")
