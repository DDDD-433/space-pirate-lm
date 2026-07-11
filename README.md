# Space Pirate LM

An end-to-end, 2M-parameter character language-model run for Apple Silicon.

The model is trained from scratch in two stages: a small TinyStories base run,
then an original space-pirate character pass for Captain Orra Quill. The
training loop comes from the reusable
[Pogo LM core](https://github.com/DDDD-433/pogo-lm).

## Model

| Setting | Value |
| --- | --- |
| Parameters | 1,995,200 |
| Layers | 4 |
| Width | 160 |
| Heads | 4 |
| MLP width | 640 |
| Context | 128 tokens |
| Vocabulary | 2,304-token byte-level BPE |

## Run

~~~bash
uv sync --python 3.12
uv run python -m unittest discover -s tests -v
~~~

Then run the pipeline from this directory:

~~~bash
# Smoke the whole pipeline
uv run python prepare.py --profile smoke
uv run pogo-tokenizer --input data/processed/smoke/train.txt --output data/tokenizer/smoke.json --vocab-size 2304
uv run pogo-encode --input-dir data/processed/smoke --tokenizer data/tokenizer/smoke.json --output-dir data/processed/smoke/tokens
uv run pogo-train --config configs/smoke.json --data-dir data/processed/smoke/tokens --run-dir artifacts/smoke

# Train the base model and character pass
uv run python prepare.py --profile full
uv run pogo-tokenizer --input data/processed/full/train.txt --output data/tokenizer/full.json --vocab-size 2304
uv run pogo-encode --input-dir data/processed/full --tokenizer data/tokenizer/full.json --output-dir data/processed/full/tokens
uv run pogo-train --config configs/base.json --data-dir data/processed/full/tokens --run-dir artifacts/base

uv run python prepare.py --profile character
uv run pogo-encode --input-dir data/processed/character --tokenizer data/tokenizer/full.json --output-dir data/processed/character/tokens
uv run pogo-train --config configs/character.json --data-dir data/processed/character/tokens --run-dir artifacts/character --init-from artifacts/base/checkpoint_final.npz
~~~

The base corpus uses eminorhan/tinystories (CDLA-Sharing-1.0) plus original
local character material. Captain Orra Quill is not based on a named franchise
character.

## Completed local run

The local M1 Pro run completed 3,000 base-training steps with a final
validation loss of 2.348. The selected character checkpoint is:

~~~text
artifacts/character/checkpoint_000375.npz
~~~

Test it with the fixed behavior prompts:

~~~bash
uv run pogo-evaluate \
  --config configs/character.json \
  --tokenizer data/tokenizer/full.json \
  --checkpoint artifacts/character/checkpoint_000375.npz \
  --cases data/eval.jsonl \
  --output artifacts/character/evaluation.json \
  --min-pass-rate 0.75
~~~

It clears 5 of the 6 stricter checks. It is a tiny from-scratch character
model, so close paraphrases can still trigger a nearby but off-topic training
response. The core goal here is a compact end-to-end training run and a
recognizable pirate voice, not broad conversational reliability.

## License

MIT. See [LICENSE](LICENSE).
