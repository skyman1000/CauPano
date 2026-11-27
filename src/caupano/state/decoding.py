"""v6 output protocol and Qwen3-VL documented single-response decoding.

No layout changes, object quotas, repeated-row deletion or truncated-JSON salvage."""

SAMPLING = dict(
    do_sample=True,
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    repetition_penalty=1.0,
    num_beams=1,
    num_return_sequences=1,
)


PRESENCE_PENALTY = 1.5


DECODING = dict(SAMPLING, presence_penalty=PRESENCE_PENALTY)
