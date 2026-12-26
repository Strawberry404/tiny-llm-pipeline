"""Stage 7: HTTP API around the fine-tuned extractor.

    uvicorn Stage7.app:app --port 8000        (run from the src folder, llama.cpp server on :8081)

POST /extract {"text": "..."}  ->  200 {"name","role","city","valid":true,"attempts":1}
                                   422 same shape with valid=false when a key is still missing
                                   502 / 504 when the model server is down / too slow
GET  /health                   ->  200 {"status":"ok","upstream":"up"|"down"}
Settings come from environment variables: LLAMA_URL, MODEL_NAME, REQUEST_TIMEOUT, MAX_ATTEMPTS.
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from Stage7 import extractor

app = FastAPI(title="tiny-llm-pipeline: /extract", version="0.1.0")


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


@app.get("/health")
def health():
    up = extractor.upstream_up(extractor.Settings())
    return {"status": "ok", "upstream": "up" if up else "down"}


@app.post("/extract")
def extract(req: ExtractRequest):
    try:
        result = extractor.extract(req.text, extractor.Settings())
    except extractor.UpstreamTimeout as e:
        raise HTTPException(status_code=504, detail=str(e))
    except extractor.UpstreamError as e:
        raise HTTPException(status_code=502, detail=str(e))
    body = {**{k: result["fields"].get(k) for k in extractor.KEYS},
            "valid": result["valid"], "attempts": result["attempts"]}
    return JSONResponse(status_code=200 if result["valid"] else 422, content=body)
