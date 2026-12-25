"""Scores the app on SAMSum test conversations that were never used in training.

python tools/evaluate.py samsum-test.csv 200      (needs: pip install rouge-score pandas)
"""
import sys
import time
from pathlib import Path

import pandas as pd
from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from summarizer.model import write
from summarizer.text import clean

rows = pd.read_csv(sys.argv[1]).dropna().sample(int(sys.argv[2]), random_state=1)
judge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
start = time.time()
got = [judge.score(clean(r.summary), write(clean(r.dialogue))) for r in rows.itertuples()]
print({k: round(100 * sum(g[k].fmeasure for g in got) / len(got), 1) for k in got[0]}, f"{(time.time() - start) / len(got):.2f} s each")
