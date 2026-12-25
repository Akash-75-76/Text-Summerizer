# ChatBrief

**Live:** https://chatbrief-two.vercel.app

Paste a long chat or any English text and get the short version. The summaries come from a T5 model that I
fine-tuned on everyday conversations.

## The model

- **Base:** Google's T5-small (60 million parameters)
- **Training data:** 4,000 conversations from the SAMSum dataset, 6 rounds, on a laptop CPU
- **Test:** 200 conversations from SAMSum's test set, never used in training

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| T5-small before training | 26.1 | 6.7 | 19.4 |
| Fine-tuned | 43.2 | 18.1 | 34.5 |
| Fine-tuned, 8-bit (this app) | 42.1 | 17.3 | 33.9 |

ROUGE counts how many words and phrases match a summary written by a person. Higher is better.
Run the test yourself with `python tools/evaluate.py samsum-test.csv 200`.

It is a small model. It can mix up who said what, so read the original before you act on a summary.

## How it works

1. `summarizer/text.py` cleans the text the same way as in training. Long text is cut between messages, never inside one.
2. `summarizer/model.py` runs the model with ONNX Runtime and picks the best of four summaries at every step (beam search).
3. The model writes only small letters, so names get their capitals back from the original text.
4. `app.py` serves the page and the API with FastAPI.

`tools/export_onnx.py` turns the PyTorch model (242 MB) into two 8-bit files (94 MB). It keeps what the decoder has
already worked out, so each new word is quick. A chat takes about one second, and PyTorch is not needed on the server.

## API

```bash
curl -X POST http://localhost:8000/summarize/ -H "Content-Type: application/json" \
  -d '{"dialogue": "Neha: Are we going on Saturday?\nArjun: Yes, I booked the rooms.", "length": "short"}'
```

Returns `summary`, `parts`, `words_before` and `words_after`. Up to 12,000 letters. Interactive docs are at `/docs`.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt pytest httpx
uvicorn app:app --reload        # http://localhost:8000
pytest
```

SAMSum is a research dataset with a non-commercial licence (CC BY-NC-ND 4.0), so this project is for learning only.

Built by [Akash Deshmukh](https://akash-deshmukh.vercel.app) with the help of AI coding tools.
