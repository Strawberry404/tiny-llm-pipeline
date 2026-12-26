# Stage 7: serve, containerize, test, CI/CD

## Why this experiment
**Question:** Can the code around an imperfect model make the service reliable, and what does that cost?

**Why it matters:** The fast Q4_K_M model sometimes drops the `city` key (Stage 4). A user of the API only sees whether the answer is complete and how long it took.

**What I expected:** Checking each reply and retrying once, with a correction message, recovers most missing keys at the price of extra latency for those requests.

**What depends on the answer:** Whether Q4_K_M is usable as it is, or whether I need to find the cause and use a larger quantization.

## Architecture
```
client --> FastAPI /extract (container 1) --> llama.cpp server + model-q4_k_m.gguf (container 2, or llama.exe on the host)
```
The model file is never copied into an image (it is about 1 GB). It is mounted as a volume, or served from the host.

## The API (`src/Stage7/`)
- `extractor.py`: the logic, no web framework. Builds the same prompt as training, calls `/v1/chat/completions`
  (temperature 0, 100 new tokens), parses the reply with `lenient_parse`, requires the keys `name`, `role`, `city`
  as non-empty strings.
- **Retry.** If a key is missing, it asks once more, with the broken reply and a correction message
  ("Your JSON is incomplete: missing city ..."). The request has to change: greedy decoding is deterministic, so
  repeating the identical request would return the identical broken reply. `MAX_ATTEMPTS` (default 2) controls it.
- `app.py`: FastAPI.
  - `POST /extract {"text": "..."}` -> 200 `{name, role, city, valid: true, attempts}`;
    422 with `valid: false` and the partial fields if a key is still missing after the retries;
    502 if the model server is down or answers an error; 504 if it times out; 422 for an empty or oversized text.
  - `GET /health` -> 200 `{"status": "ok", "upstream": "up" | "down"}`.
  - Settings by environment variable: `LLAMA_URL` (default `http://localhost:8081`), `MODEL_NAME` (`model-q4_k_m`),
    `REQUEST_TIMEOUT` (60), `MAX_ATTEMPTS` (2).
- `stage7_eval_api.py`: sends val and test through the running service and reports valid rate, how many replies
  needed the retry, and field accuracy. This is the measurement that tells whether the retry helps on the real model.

## Run it (Windows, PowerShell, from the repo root)
```powershell
# 1. model server (as in Stage 4)
llama.exe serve -m results\model-q4_k_m.gguf --port 8081

# 2. API, in a second terminal (.venv active; pip install -r requirements-api.txt once)
cd src
uvicorn Stage7.app:app --port 8000

# 3. try it
curl.exe -X POST localhost:8000/extract -H "Content-Type: application/json" -d "{\"text\": \"Amina Alaoui works as a nurse. Amina Alaoui lives in Rabat.\"}"

# 4. score it on val and test (from the repo root)
python src\Stage7\stage7_eval_api.py --url http://localhost:8000 --tag api
```

## Docker
```powershell
docker build -t tiny-llm-api .
# API in a container, model server stays on the host (cheapest on disk and fastest, uses your GPU):
docker run --rm -p 8000:8000 -e LLAMA_URL=http://host.docker.internal:8081 tiny-llm-api
# or both in containers (llama.cpp on CPU):
docker compose up --build
```
- `Dockerfile`: `python:3.11-slim`, only fastapi + uvicorn + requests (no torch), non-root user, `HEALTHCHECK` on `/health`.
- `.dockerignore` keeps `results/`, `.venv`, `data/` and every `*.gguf` out of the build context.
- `docker-compose.yml`: `llama` (official llama.cpp server image, `./results` mounted read-only) + `api`.
- `Makefile` has the same commands for Linux/macOS. `make` is not installed on Windows by default.
- Docker Desktop images use disk: run `docker system prune` afterwards.

## Tests and CI
- `pytest` (config in `pytest.ini`) runs without a GPU, torch or a model:
  `test_eval_utils.py` (the metric code: code fence, missing city, extra key, wrong value, not JSON),
  `test_dataset.py` (sizes, keys, no leakage, reproducible), `test_extractor.py` (retry logic against a fake model
  server, timeouts, upstream errors), `test_api.py` (status codes and body shape), plus the earlier hardware and
  memory-calculator tests. One test (prompts identical to the training prompts) needs torch and skips on CI.
- `.github/workflows/ci.yml`: on every push and pull request, job 1 = `ruff` (real bugs only, see `ruff.toml`) +
  `pytest`; job 2 = build the Docker image, start it, check `/health`.
- `.github/workflows/release.yml` (CD): when you push a tag such as `v0.1.0`, builds the API image, pushes it to
  `ghcr.io/<owner>/tiny-llm-api`, and creates a GitHub Release with `benchmark.csv` and the trade-off plot attached.
  The first pushed package is private by default: set it to public in the package settings on GitHub if you want it public.
  There is no deploy-to-server step on purpose: there is no GPU host and no users to deploy for.

## Results
| Check | Result |
|---|---|
| pytest | 40 passed, 1 skipped (needs torch), 7 s |
| ruff | clean |
| End to end against a fake model server that drops `city` on the first try | the API returned the complete JSON on attempt 2; `/health` ok; empty text -> 422 |
| Retry effect on the real Q4_K_M model (`stage7_eval_api.py`, 2026-12-26) | **valid 1.000 on val and test, field_acc 1.000**. 15.3% of val and 18.7% of test requests needed the retry, and every one of them was fixed on the second attempt. Without the retry the same model was valid on 84% / 82% (Stage 4, all failures were a missing `city`). |
| Time per request | 774 s for 150 val requests and 807 s for 150 test requests = about 5.2 s per request, versus about 2.5 s per request in the Stage 4 eval (758 s for 300). The retries alone would predict about 2.9 s, so part of the slowdown is **not explained yet**. |
| `docker build`, `docker compose up`, the workflows on GitHub | **not run yet** (no Docker in the environment where these were written) |

## What is still open
- The retry is a mitigation, not a diagnosis. It fixed all 51 `city` drops, which supports the reading that the model
  knows the city and only closes the object too early; the cause (merge, conversion or quantization) is still to be found in Stage 4.
  If the F16 GGUF does not drop `city`, quantization is the cause and a higher-bit quant (Q5_K_M, Q6_K) could remove the retry cost.
- Latency: a retry doubles the request time. Report the share of requests that needed it.
- No authentication or rate limiting: not needed for a local demo, required before any public deployment.
