# caribbean

A hosted, cited RAG API: deployed, live at [caribbean-rag.fly.dev](https://caribbean-rag.fly.dev), containerized on Fly.io, backed by real Postgres+pgvector (Neon), real Voyage embeddings, real Claude generation. The cloud sibling of [stacks](https://github.com/rajanshxrma/stacks), which does the same job entirely on-device.

**Private by design:** every paid endpoint (`/ingest`, `/query`) requires an API key that only I hold, no one else can trigger a Voyage or Claude API charge against this deployment. `/health` is the only public route, and it does nothing but return a status string.

```
$ curl -X POST https://caribbean-rag.fly.dev/query \
    -H "x-api-key: $KEY" -H "content-type: application/json" \
    -d '{"question": "What was Q3 revenue?"}'
```

Upload a document, ask a question, get an answer with `[source, page]` citations. Claude is told to answer only from the retrieved text and to say so when the documents don't cover the question. Built on Claude for generation and Voyage AI for embeddings, backed by Postgres + pgvector.

## Architecture

```
POST /ingest  →  chunk (sliding window)  →  embed (Voyage)  →  store (pgvector)
POST /query   →  embed query (Voyage)    →  retrieve (cosine similarity)  →  generate (Claude, cited)
```

- **`chunker.py`**: sliding-window text chunking, page-aware for PDFs. Ported unchanged from `stacks`; chunking logic has nothing to do with where the vectors end up living.
- **`embeddings.py`**: Voyage AI, asymmetric document/query embeddings.
- **`vectorstore.py`**: Postgres + pgvector (HNSW index, cosine distance), replacing `stacks`' brute-force NumPy JSON index with something multiple API instances can share.
- **`generator.py`**, Claude (`claude-opus-4-8`), grounded generation with a hard rule: answer only from retrieved context, cite every claim, admit when the indexed documents don't cover the question.
- **`auth.py`**: API key auth + in-memory per-key rate limiting.
- **`api.py`**, FastAPI app tying it together: `POST /ingest`, `POST /query`, `GET /health`.

## Why this exists

Most of my other projects (`maxwell`, `Keep`, `langchain-apple-foundation-models`) run entirely on-device: Apple Silicon, Apple's on-device Foundation Models, no cloud calls. `caribbean` is the deliberate exception: a real deployed, containerized cloud service (auth, rate limiting, a managed Postgres instance, a public URL) built to prove the same engineering discipline (grounded generation, no-mock integration tests, real bugs found and fixed) works in a standard cloud-backend shape too.

## Local development

```bash
docker compose up -d postgres          # real Postgres+pgvector, no mocks
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env                   # fill in DATABASE_URL / VOYAGE_API_KEY / ANTHROPIC_API_KEY / API_KEYS
pytest
uvicorn caribbean.api:app --reload
```

## Deploy

Database is [Neon](https://neon.tech) (pgvector enabled by default, generous free tier) rather than Fly's own Managed Postgres: Fly's Basic MPG plan priced out at $38/month for a portfolio-scale service, so Neon's free tier is the deliberate choice, not an oversight.

```bash
fly apps create caribbean-rag
fly secrets set CARIBBEAN_DATABASE_URL=... CARIBBEAN_VOYAGE_API_KEY=... \
    CARIBBEAN_ANTHROPIC_API_KEY=... CARIBBEAN_API_KEYS=...
fly deploy
```

## Real engineering challenges

- **pgvector type-registration chicken-and-egg.** `asyncpg.create_pool(init=register_vector)` registers the Postgres `vector` type on every new connection at connect time, but on a fresh database, that lookup fails before `CREATE EXTENSION vector` has ever run, because the pool's first connection triggers the init callback before any application code gets a chance to create the extension. Caught immediately by the no-mock test suite (real Postgres, not a fake) the first time it ran against a clean container: `ValueError: unknown type: public.vector`. Fixed by bootstrapping the extension on a plain, un-initialized connection *before* the real pool (with its type-registering init) is ever created, see `vectorstore.py::VectorStore.connect()`.
- **Sync SDKs inside an async API.** Both the Voyage and Anthropic Python SDKs are synchronous, blocking HTTP clients: calling them directly inside a FastAPI `async def` endpoint would stall the event loop for every other in-flight request while one embedding or generation call is in progress. Every call site (`/ingest`, `/query`, `retriever.py`) wraps the blocking call in `starlette.concurrency.run_in_threadpool` so one slow request never head-of-line-blocks the rest of the service.
- **Auth resolution had to support two different environments.** Production needs an explicit API key (a Fly secret under this service's own `CARIBBEAN_` prefix, which the Anthropic SDK won't discover on its own). Local dev is simpler with the `ant auth login` profile chain the SDK resolves automatically when no key is passed. `generator.py`'s client construction branches on whether a key is configured rather than forcing one shape on both environments.
- **`httpx.ASGITransport` doesn't run FastAPI's lifespan.** The full-pipeline test passed auth and validation checks fine, then hit `AttributeError: 'State' object has no attribute 'store'` the moment it reached a code path that actually used the database, because httpx's ASGI transport never triggers the app's startup/shutdown hooks the way real uvicorn does, so `app.state.store` was never set. A real bug, but a test-harness one, not a production one (a deployed instance always runs lifespan on boot). Fixed by wrapping the test client in `app.router.lifespan_context(app)`, see `tests/test_api.py::_client()`.
- **First deploy shipped the wrong database URL.** The Fly secret was set from a shell variable that had been correctly exported earlier, but in a *different* command invocation, and shell state doesn't persist across separate invocations. The deployed secret silently fell back to a `.env` file that still held the local Docker Postgres address (`localhost:5433`, meaningless inside a Fly container). Result: the app crash-looped (`exit_code=3`, restarting every ~2 minutes) because `asyncpg` hung trying to reach a database that was never actually configured. Fly's own deploy warning ("not listening on the expected address") was the first real signal; `fly machine status`'s event log (showing the exact crash/restart timestamps) confirmed it wasn't a code bug. Fixed by setting the secret with the real connection string hardcoded directly in the command (no variable indirection) rather than trusting cross-command shell state.
- **The no-mock test suite has a real cost, and it was invisible until it wasn't.** `test_generator.py` makes real Claude calls on every full-suite run (that's the point: no mocked model). During iterative debugging the suite got re-run repeatedly, and each run re-fired those calls against `claude-opus-4-8` with adaptive thinking on, which bills thinking tokens the same whether they're shown or not. Result: real, non-trivial spend from re-running tests, not from anything a user did. Fixed two ways: `generator.py` now only sends `thinking`/`effort` params for models that actually support them (was previously unconditional: a real robustness gap, not just a cost one, since pointing `CARIBBEAN_GENERATION_MODEL` at an older model would have 400'd), and `tests/conftest.py` defaults test runs to `claude-haiku-4-5`, cheap, fast, and the grounding-contract tests don't need frontier intelligence to verify "does the model cite its sources correctly." Production is unaffected: `fly.toml` pins `claude-opus-4-8` explicitly regardless of the test default.

## Known limitations

- **In-memory rate limiting** is correct for one Fly.io machine and wrong the moment the service scales past one instance (each instance enforces its own independent limit). The fix is a shared counter (Redis `INCR`+`EXPIRE`), not a rewrite: deferred because stage 1 doesn't need it yet.

## Status

**Live and fully verified**, end to end, against real infrastructure, nothing here is asserted from reading the code:

- 31 tests, no mocks anywhere in the suite. CI runs the 23 that only need a real Postgres+pgvector and skips the 8 that call Voyage or Claude, since those need real keys.
- Deployed to Fly.io at [caribbean-rag.fly.dev](https://caribbean-rag.fly.dev). Directly curled in production: `/health` (200), `/ingest` with a wrong key (401, correctly rejected before any paid API call fires), and the full `/ingest → /query` pipeline, a real document in, a real cited answer out.
- Scales to zero when idle (`auto_stop_machines`), confirmed live: one of the two provisioned machines returns to `stopped` automatically between requests.

If you found this useful, consider starring the repo. It helps other people find it.
