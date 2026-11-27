"""Delta-only wire API; unchanged v6.3 categories, identities and geometry.

Models choose an allowed class LABEL. The pinned table determines the integer ID.
Observed records are reference context, never predictions to reclassify or edit."""

from copy import deepcopy

import caupano.observation.taxonomy as taxonomy
import caupano.state.cue_contract as cue_contract

LABEL_TO_ID = {name: int(cid) for cid, name in cue_contract.classes().items()}


def generation_context(b):
    """Compact read-only LM context, not a replacement for frozen measured O."""
    result = deepcopy(b)
    result["scope"] = "READ_ONLY_OBSERVED_REFERENCE_CONTEXT"
    cats = taxonomy.vocabulary()["categories"]
    result["observed"] = [
        dict(
            id=o["id"],
            observed_name=o["name"],
            observed_category=cats.get(str(o["category_id"]), "unmapped"),
            center_m=[round(x, 3) for x in o["center_m"]],
            size_aabb_m=[round(x, 3) for x in o["size_aabb_m"]],
            bbox_xyxy_norm=o["bbox_xyxy_norm"],
        )
        for o in b["observed"]
    ]
    return result
