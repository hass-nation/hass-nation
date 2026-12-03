# Earnings Sentiment API

A small FastAPI service that scores the tone of earnings-call transcripts and SEC filings with FinBERT ([`yiyanghkust/finbert-tone`](https://huggingface.co/yiyanghkust/finbert-tone)).

```
POST /analyze
```

## Request

```json
{ "text": "Revenue grew 12% year over year, and margins expanded..." }
```

Text must be between 50 and 150,000 characters.

## Response

```json
{
  "sentiment": "positive",
  "confidence": 0.8421,
  "scores": { "positive": 0.8421, "negative": 0.0432, "neutral": 0.1147 },
  "chunks_analyzed": 3,
  "processing_time_ms": 412
}
```

`GET /health` returns `{"status": "ok"}` for load balancers and platform health checks.

## How long documents are handled

BERT reads at most 512 tokens, and filings are far longer than that. `model.py` splits the text on sentence boundaries, packs sentences into chunks of at most 450 tokens, scores each chunk, then averages the class probabilities weighted by chunk length. That keeps one stray sentence from dominating a 40-page document.

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

The model is loaded once at startup through FastAPI's lifespan handler, so the first request doesn't pay the download cost. The first start pulls the FinBERT weights from Hugging Face and needs a few hundred MB of disk.

## Deploy

The repo includes a `Procfile` and `railway.json` for Railway:

```
web: uvicorn main:app --host 0.0.0.0 --port $PORT
```

`torch` and `transformers` make the image large; on a small instance, expect the first build and cold start to be slow.

## Notes

FinBERT is trained on financial news and analyst text. It is a useful first pass over filings, not an investment signal, and it is not financial advice.
