"""Greedy finite choice for ambiguous floor-support flags."""

import json
from copy import deepcopy

from caupano.state.schema import write


class TokenTrie:
    def __init__(self, sequences, prompt_length):
        self.root = {}
        self.prompt_length = prompt_length
        for seq in sequences:
            node = self.root
            for token in seq:
                node = node.setdefault(token, {})

    def __call__(self, batch_id, input_ids):
        node = self.root
        for token in input_ids[self.prompt_length :].tolist():
            if token not in node:
                raise ValueError("Generated token left the declared finite domain")
            node = node[token]
        if not node:
            raise ValueError("Generation continued after finite choice EOS")
        return list(node)


def finite_choice(q, image, prompt, candidates, path):
    """Greedy trie-constrained layout proposal, NOT a normalized SCM mechanism.

    IDs and possible support targets are serialized by the program. The model
    can select one complete candidate only; it cannot rewrite the inventory.
    """
    if not candidates or len({json.dumps(c, sort_keys=True) for c in candidates}) != len(candidates):
        raise ValueError("Need distinct finite choices")
    tok = q.processor.tokenizer
    eos = tok.eos_token_id
    if type(eos) is not int:
        raise ValueError("Need a single tokenizer EOS")
    texts = [json.dumps(c, ensure_ascii=False, separators=(",", ":")) for c in candidates]
    seqs = [tok.encode(t, add_special_tokens=False) + [eos] for t in texts]
    if len({tuple(s) for s in seqs}) != len(seqs):
        raise ValueError("Tokenized finite choices collide")
    content = ([dict(type="image")] if image is not None else []) + [
        dict(
            type="text",
            text=prompt
            + "\nSelect exactly one complete JSON value from this finite domain:\n"
            + "\n".join(texts),
        )
    ]
    prefix = q.processor.apply_chat_template(
        [dict(role="user", content=content)], tokenize=False, add_generation_prompt=True
    )
    inputs = dict(text=[prefix], return_tensors="pt")
    if image is not None:
        inputs["images"] = [image]
    encoded = q.processor(**inputs).to(q.model.device)
    encoded.pop("token_type_ids", None)
    length = encoded.input_ids.shape[1]
    trie = TokenTrie(seqs, length)
    write(
        path.with_suffix(".request.json"),
        dict(
            method="finite_token_trie_greedy_layout_v1",
            prompt=prompt,
            candidates=candidates,
            image_used=image is not None,
            semantic_validity_verified=False,
        ),
    )
    with q.torch.inference_mode():
        result = q.model.generate(
            **encoded,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            min_new_tokens=0,
            min_length=0,
            num_beams=1,
            num_return_sequences=1,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else eos,
            max_new_tokens=max(map(len, seqs)),
            eos_token_id=eos,
            prefix_allowed_tokens_fn=trie,
        )
    answer = result[0, length:].tolist()
    raw = q.processor.batch_decode(result[:, length:], skip_special_tokens=True)[0]
    path.write_text(raw)
    write(
        path.with_suffix(".generation.json"),
        dict(
            generated_tokens=len(answer),
            ended_with_eos=bool(answer and answer[-1] == eos),
            method="finite_token_trie_greedy_layout_v1",
        ),
    )
    if answer not in seqs:
        raise ValueError("Incomplete finite choice; raw reply preserved")
    value = deepcopy(candidates[seqs.index(answer)])
    write(path.with_suffix(".json"), value)
    return value
