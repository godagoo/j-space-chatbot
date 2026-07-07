# SPDX-License-Identifier: MIT
# A tiny interactive playground for the Jacobian lens.
#
# Type a question and watch what a language model is internally "disposed to
# say" at every layer and token position — the concepts that form inside it
# before it writes a single word.
#
#   python ask.py                         # live REPL: type questions one by one
#   python ask.py "why is the sky blue?"  # one-shot
#   python ask.py --raw "The capital of France is"   # raw text, no chat wrapping
#   python ask.py --model Qwen/Qwen3.5-4B "..."      # bigger, smarter model
#
# In the REPL:  :raw <text> = one raw-text prompt   ·   :q = quit
#
# Built on Anthropic's Jacobian lens (https://github.com/anthropics/jacobian-lens),
# companion code for "Verbalizable Representations Form a Global Workspace in
# Language Models" (https://transformer-circuits.pub/2026/workspace/index.html).
from __future__ import annotations

import os

# Let unsupported ops fall back to CPU on Apple Silicon (harmless elsewhere).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers

import jlens
from jlens.vis import build_page, compute_slice

# model -> (lens file inside the neuronpedia repo, hub revision)
# All ungated. Add your own HuggingFace decoder + a fitted lens the same way.
LENS_FILES = {
    "Qwen/Qwen3.5-0.8B": (
        "qwen3.5-0.8b/jlens/Salesforce-wikitext/Qwen3.5-0.8B_jacobian_lens.pt",
        None,
    ),
    "Qwen/Qwen3-1.7B": (
        "qwen3-1.7b/jlens/Salesforce-wikitext/Qwen3-1.7B_jacobian_lens.pt",
        None,
    ),
    "Qwen/Qwen3.5-4B": (
        "qwen3.5-4b/jlens/Salesforce-wikitext/Qwen3.5-4B_jacobian_lens_n1000.pt",
        "qwen-n1000",
    ),
}
LENS_REPO = "neuronpedia/jacobian-lens"
OUT_DIR = Path("slices")


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _open_in_browser(path: Path) -> None:
    """Open a local HTML file in the default browser, cross-platform."""
    uri = path.resolve().as_uri()
    try:
        system = platform.system()
        if system == "Darwin":
            subprocess.run(["open", str(path.resolve())], check=False)
        elif system == "Windows":
            os.startfile(str(path.resolve()))  # type: ignore[attr-defined]
        else:  # Linux / other
            subprocess.run(["xdg-open", uri], check=False)
    except Exception:
        import webbrowser

        webbrowser.open(uri)


def slugify(text: str, n: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:n] or "prompt").strip("-")


class Playground:
    def __init__(self, model_name: str) -> None:
        if model_name not in LENS_FILES:
            raise SystemExit(
                f"No lens mapped for {model_name}.\n"
                f"Known models: {', '.join(LENS_FILES)}"
            )
        lens_file, revision = LENS_FILES[model_name]
        self.device = pick_device()
        print(f"[ask] device = {self.device}")

        t0 = time.time()
        print(f"[ask] loading {model_name} (first run downloads it) ...")
        hf_model = transformers.AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16
        ).to(self.device)
        self.hf_model = hf_model
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
        self.model = jlens.from_hf(hf_model, self.tokenizer)
        self.has_chat = getattr(self.tokenizer, "chat_template", None) is not None
        print(
            f"[ask] ready in {time.time() - t0:.0f}s -> {self.model} "
            f"(chat template: {self.has_chat})"
        )

        print(f"[ask] loading lens {lens_file.split('/')[0]} ...")
        self.lens = jlens.JacobianLens.from_pretrained(
            LENS_REPO, filename=lens_file, revision=revision
        )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self._n = 0

    def _format(self, text: str, raw: bool) -> tuple[str, str]:
        """Return (prompt_string_for_the_model, human_label)."""
        if raw or not self.has_chat:
            return text, "raw"
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return prompt, "question"

    def _peek_answer(self, prompt: str, max_new_tokens: int = 24) -> str:
        """Greedily continue the prompt so you can see what it would actually say."""
        try:
            ids = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.hf_model.generate(
                    **ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            new = out[0][ids["input_ids"].shape[1]:]
            return self.tokenizer.decode(new, skip_special_tokens=True).strip()
        except Exception as e:  # generation is a bonus, never block the render
            return f"(couldn't generate: {type(e).__name__})"

    def ask(self, text: str, *, raw: bool = False, generate: bool = True) -> Path:
        prompt, kind = self._format(text, raw)
        self._n += 1
        print(f"\n[ask] ({kind}) {text!r}")

        if generate:
            print("[ask] the model would answer ...")
            print("      -> " + (self._peek_answer(prompt) or "(empty)"))

        t = time.time()
        slice_data = compute_slice(
            self.model, self.lens, prompt, mask_display=True, max_tracked=256
        )
        page, _, _ = build_page(
            slice_data,
            prompt,
            title=text if len(text) < 60 else text[:57] + "...",
            description=f"Jacobian-lens readout ({kind} mode). "
            "Click a cell to pin a token; the bottom row is the real output.",
        )
        out = OUT_DIR / f"{self._n:02d}-{slugify(text)}.html"
        out.write_text(page)
        print(f"[ask] slice -> {out}  ({time.time() - t:.1f}s)")
        _open_in_browser(out)
        return out

    def repl(self) -> None:
        print("\n" + "=" * 62)
        print(" Type a question and press Enter — a slice page opens in your")
        print(" browser showing what the model is 'thinking' internally.")
        print("   :raw <text>   read out a raw-text prompt (no chat wrapping)")
        print("   :q            quit")
        print("=" * 62)
        while True:
            try:
                line = input("\nask > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[ask] bye")
                return
            if not line:
                continue
            if line in (":q", ":quit", ":exit"):
                print("[ask] bye")
                return
            if line.startswith(":raw "):
                self.ask(line[5:].strip(), raw=True)
            else:
                self.ask(line)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Jacobian-lens prompt playground: see what a model is "
        "internally disposed to say."
    )
    ap.add_argument("prompts", nargs="*", help="questions to render (omit for a live REPL)")
    ap.add_argument(
        "--model",
        default="Qwen/Qwen3.5-0.8B",
        help=f"one of: {', '.join(LENS_FILES)} (default: %(default)s)",
    )
    ap.add_argument("--raw", action="store_true", help="treat prompts as raw text")
    ap.add_argument(
        "--no-generate",
        action="store_true",
        help="skip the 'what it would answer' peek (a bit faster)",
    )
    args = ap.parse_args()

    jlens.configure_logging()
    pg = Playground(args.model)
    if args.prompts:
        for p in args.prompts:
            pg.ask(p, raw=args.raw, generate=not args.no_generate)
    else:
        pg.repl()


if __name__ == "__main__":
    main()
