"""Runs the fine-tuned T5 with ONNX Runtime and picks the best summary with beam search."""
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .text import clean, recase, split

MODEL = Path(__file__).resolve().parent.parent / "model"
END, PAD, READ = 1, 0, 480
LENGTHS = {"short": (6, 45, 0.6), "normal": (10, 90, 1.0)}  # fewest and most tokens, and how much longer ones are liked


@lru_cache(maxsize=1)
def load():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    make = lambda name: ort.InferenceSession(str(MODEL / name), opt, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    return tok, make("encoder.onnx"), make("decoder.onnx")


def encode(text: str) -> list[int]:
    ids = load()[0].encode(text).ids
    return ids if ids and ids[-1] == END else ids + [END]


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def write(text: str, length: str = "normal", beams: int = 4) -> str:
    """Keeps the 4 best unfinished summaries at every step and returns the best finished one."""
    tok, encoder, decoder = load()
    least, most, longer = LENGTHS[length]
    ids = np.array([encode(text)[:512]], np.int64)
    mask = np.ones_like(ids)
    cross = np.repeat(encoder.run(None, {"ids": ids, "mask": mask})[0], beams, axis=2)
    mask = np.repeat(mask, beams, axis=0)
    past = np.zeros((*cross.shape[:4], 0, cross.shape[5]), np.float32)
    rows = [[PAD] for _ in range(beams)]
    scores = np.array([0.0] + [-1e9] * (beams - 1))
    done: list[tuple[float, list[int]]] = []
    for step in range(most):
        last = np.array([[r[-1]] for r in rows], np.int64)
        logits, past = decoder.run(None, {"ids": last, "mask": mask, "cross": cross, "past": past})
        odds = log_softmax(logits)
        odds[:, 32000:] = -1e9  # T5's blank markers are not words
        if step < least:
            odds[:, END] = -1e9
        for i, r in enumerate(rows):  # never repeat the same three pieces
            for j in range(1, len(r) - 2):
                if r[j : j + 2] == r[-2:]:
                    odds[i, r[j + 2]] = -1e9
        total = scores[:, None] + odds
        best = np.argpartition(-total.ravel(), 2 * beams)[: 2 * beams]
        best = best[np.argsort(-total.ravel()[best])]
        keep = []
        for b in best:
            row, piece = divmod(int(b), odds.shape[1])
            if piece == END:
                done.append((total[row, piece] / (step + 1) ** longer, rows[row][1:]))
            elif len(keep) < beams:
                keep.append((row, piece, total[row, piece]))
        done.sort(key=lambda d: -d[0])
        # Stop when nothing still being written can beat what is finished.
        if len(done) >= beams and keep[0][2] / most**longer < done[beams - 1][0]:
            break
        rows = [rows[r] + [p] for r, p, _ in keep]
        scores = np.array([s for *_, s in keep])
        past = past[:, :, [r for r, *_ in keep]]
    if not done:
        done = [(0.0, rows[0][1:])]
    return tok.decode(done[0][1], skip_special_tokens=True).strip()


def summarize(text: str, length: str = "normal") -> dict:
    parts = split(text, lambda t: len(encode(t)), READ)
    made = [recase(write(clean(p), length), text) for p in parts]
    # Parts of one long chat can say the same thing. Each sentence is kept once.
    lines = [s for m in made for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", m) if s]
    summary = " ".join(dict.fromkeys(lines))
    return {"summary": summary, "parts": len(parts), "words_before": len(text.split()), "words_after": len(summary.split())}
