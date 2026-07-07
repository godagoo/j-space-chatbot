# 🔎 See what a language model is *thinking*

Type a question. Watch the concepts light up inside the model — layer by layer —
*before* it writes a single word of its answer.

This is a small, friendly playground built on top of **Anthropic's Jacobian
lens**. The lens reads out what an internal activation is "disposed to make the
model say," at every layer and every token position. You get an interactive
page you can click around in.

The classic example: give the model *"the country shaped like a boot"* and,
several layers deep, the lens surfaces **boot → heel → Italy** — even though the
word "Italy" never appears in your prompt. You're watching it think.

> Built on [`anthropics/jacobian-lens`](https://github.com/anthropics/jacobian-lens),
> companion code for the paper
> [*Verbalizable Representations Form a Global Workspace in Language Models*](https://transformer-circuits.pub/2026/workspace/index.html).
> All the clever maths is theirs. This repo is just a nice front door.

---

## What you need

- **Python 3.10+**
- ~2 GB of disk for the small model (downloaded once, automatically)
- A laptop. That's it — it runs on **Apple Silicon (Metal)**, an **NVIDIA GPU**,
  or plain **CPU**. No GPU required for the small model.

The first run downloads a small open model (`Qwen3.5-0.8B`) and its lens from
HuggingFace to your machine. After that it's offline and instant.

## Setup

The fastest way is with [`uv`](https://docs.astral.sh/uv/) (a modern Python
package manager):

```bash
git clone https://github.com/godagoo/jlens-playground.git
cd jlens-playground
uv sync          # installs everything, including Anthropic's jlens from GitHub
```

Prefer plain pip? A virtual environment + `pip install -e .` works too:

```bash
git clone https://github.com/godagoo/jlens-playground.git
cd jlens-playground
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

## Use it

**Live mode** — type questions one after another, the model stays loaded:

```bash
uv run python ask.py
```

```
ask > why do people procrastinate?
ask > what happens if I eat a whole watermelon?
ask > :raw The capital of France is
ask > :q
```

Each question prints what the model *would answer*, then opens a browser tab
showing what it was thinking internally.

**One-shot mode:**

```bash
uv run python ask.py "why is the sky blue?"
```

**Want smarter answers?** The default 0.8B model is tiny and fast (and fun —
it's often confidently wrong, which is its own kind of interesting). Step up to
the 4B for better answers (bigger download, ~10 GB):

```bash
uv run python ask.py --model Qwen/Qwen3.5-4B
```

## Reading a slice page

You get a grid: **token positions across the top, layers down the side.**

- Each **cell** = the lens's top word at that (position, layer). The little
  superscript is that word's rank in the model's whole vocabulary.
- **Click a cell** to pin its token — the charts at the bottom then track how
  that word's rank rises and falls through the network.
- The **bottom row** is the model's *actual* output.

Try this: ask something the small model gets wrong, then scan the middle layers
to see whether the *right* answer ever flickered internally before it committed
to the wrong one. The gap between what a model thinks and what it says is the
whole game.

## Models included

| Model | Size | Notes |
|-------|------|-------|
| `Qwen/Qwen3.5-0.8B` | ~2 GB | Default. Fast, runs anywhere, often charmingly wrong. |
| `Qwen/Qwen3-1.7B`   | ~4 GB | A middle ground. |
| `Qwen/Qwen3.5-4B`   | ~10 GB | Best answers, needs more RAM/VRAM. |

All are open-weight and ungated. You can wire up any other HuggingFace decoder
that has a fitted lens in the [`neuronpedia/jacobian-lens`](https://huggingface.co/neuronpedia/jacobian-lens)
collection — just add it to the `LENS_FILES` map in `ask.py`.

## Troubleshooting

- **First run is slow / seems stuck** — it's downloading the model. Watch your
  network; it only happens once.
- **Out of memory on the 4B** — use the default 0.8B, or `--model Qwen/Qwen3-1.7B`.
- **Browser tab didn't open** — the page still got written to `slices/`; open it
  by hand.

## Credits & license

The lens, the science, and the heavy lifting are Anthropic's — see the
[paper](https://transformer-circuits.pub/2026/workspace/index.html) and the
[jacobian-lens repo](https://github.com/anthropics/jacobian-lens) (Apache-2.0).

This wrapper is MIT licensed. Model weights and datasets you download at runtime
are subject to their own licenses.
