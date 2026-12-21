"""Resumable, batched indexer for Healin.

Runs in the background at container start (see Dockerfile). Safe to run again:
chunk ids are derived from the chunk text and page, so a re-run only embeds what
is missing. Works in small batches and logs progress after each one, so a rate
limit, a spin-down or a restart leaves a partial index that is still queryable,
and the log says exactly how far it got.

Env:
  PINECONE_API_KEY, GOOGLE_API_KEY   required (missing => logs and exits 0)
  PINECONE_INDEX_NAME                default medical-chatbot
  INGEST_DATA_DIR                    default data/
  INGEST_BATCH                       default 48 chunks per embedding request
  INGEST_CHUNK_SIZE / _OVERLAP       default 1000 / 100 characters
  INGEST_TIME_BUDGET_SECONDS         default 0 (no limit); stop cleanly when hit
"""

import hashlib
import os
import time
import traceback

from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "").strip()
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "").strip()
INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "medical-chatbot").strip()
DATA_DIR = os.environ.get("INGEST_DATA_DIR", "data/")
BATCH = int(os.environ.get("INGEST_BATCH", "20"))
PAUSE = float(os.environ.get("INGEST_PAUSE_SECONDS", "14"))
RATE_LIMIT_SLEEP = int(os.environ.get("INGEST_RATE_LIMIT_SLEEP", "65"))
CHUNK_SIZE = int(os.environ.get("INGEST_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.environ.get("INGEST_CHUNK_OVERLAP", "100"))
TIME_BUDGET = int(os.environ.get("INGEST_TIME_BUDGET_SECONDS", "0"))
DIMENSION = 768


def log(msg):
    print("[ingest] " + str(msg), flush=True)


def chunk_id(source, page, text):
    h = hashlib.sha1()
    h.update(str(source).encode("utf-8", "ignore"))
    h.update(b"|")
    h.update(str(page).encode("utf-8", "ignore"))
    h.update(b"|")
    h.update(text.encode("utf-8", "ignore"))
    return h.hexdigest()[:32]


def iter_chunks():
    """Yield (id, text, metadata) one page at a time so memory stays flat."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from pypdf import PdfReader

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    pdfs = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf"))
    if not pdfs:
        log("no PDF found in %s - nothing to index" % DATA_DIR)
        return
    for name in pdfs:
        path = os.path.join(DATA_DIR, name)
        reader = PdfReader(path)
        total_pages = len(reader.pages)
        log("reading %s (%d pages)" % (path, total_pages))
        for page_no, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                log("page %d of %s unreadable: %s" % (page_no, name, exc))
                continue
            text = text.strip()
            if not text:
                continue
            for piece in splitter.split_text(text):
                piece = piece.strip()
                if len(piece) < 40:
                    continue
                yield chunk_id(path, page_no, piece), piece, {
                    "text": piece,
                    "source": path,
                    "page": page_no,
                }
            if page_no % 200 == 0:
                log("scanned page %d/%d of %s" % (page_no, total_pages, name))


def existing_ids(index, ids):
    """Return the subset of ids already present in the index."""
    present = set()
    for i in range(0, len(ids), 500):
        window = ids[i:i + 500]
        try:
            res = index.fetch(ids=window)
        except Exception as exc:
            log("fetch failed (%s) - assuming none present" % exc)
            return set()
        vectors = getattr(res, "vectors", None)
        if vectors is None and isinstance(res, dict):
            vectors = res.get("vectors") or {}
        present.update(list(vectors or {}))
    return present


def embed_with_retry(embeddings, texts, tries=8):
    """Free-tier embedding quota is ~100 contents per minute; wait it out
    instead of failing the run, so the index keeps filling in the background."""
    for attempt in range(1, tries + 1):
        try:
            return embeddings.embed_documents(texts)
        except Exception as exc:
            msg = str(exc)
            limited = any(k in msg.lower() for k in ("429", "quota", "rate", "resource_exhausted", "exhausted"))
            if attempt == tries:
                raise
            if limited:
                log("rate limited (attempt %d) - sleeping %ds before retrying" % (attempt, RATE_LIMIT_SLEEP))
                time.sleep(RATE_LIMIT_SLEEP)
            else:
                delay = 4 * attempt
                log("embed attempt %d failed (%s: %s), retrying in %ds" % (attempt, type(exc).__name__, msg[:160], delay))
                time.sleep(delay)


def main():
    started = time.time()
    if not PINECONE_API_KEY or not GOOGLE_API_KEY:
        log("missing PINECONE_API_KEY or GOOGLE_API_KEY - skipping indexing")
        return 0

    os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

    from pinecone import Pinecone, ServerlessSpec

    from src.helper import get_google_embeddings

    pc = Pinecone(api_key=PINECONE_API_KEY)
    if not pc.has_index(INDEX_NAME):
        log("creating index %s (%d dims, cosine, aws us-east-1)" % (INDEX_NAME, DIMENSION))
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    index = pc.Index(INDEX_NAME)
    embeddings = get_google_embeddings()

    try:
        before = index.describe_index_stats().total_vector_count
    except Exception as exc:
        before = -1
        log("index stats unavailable: %s" % exc)
    log("index %s currently holds %s vectors" % (INDEX_NAME, before))

    batch = []
    done = 0
    skipped = 0
    failed = 0
    for cid, text, meta in iter_chunks():
        batch.append((cid, text, meta))
        if len(batch) < BATCH:
            continue
        done, skipped, failed = flush(index, embeddings, batch, done, skipped, failed)
        batch = []
        time.sleep(PAUSE)
        if TIME_BUDGET and (time.time() - started) > TIME_BUDGET:
            log("time budget reached - stopping cleanly with a queryable partial index")
            break
    if batch:
        done, skipped, failed = flush(index, embeddings, batch, done, skipped, failed)

    try:
        after = index.describe_index_stats().total_vector_count
    except Exception:
        after = -1
    log("finished: embedded %d new chunks, %d already present, %d failed; index now holds %s vectors (was %s)"
        % (done, skipped, failed, after, before))
    return 0


def flush(index, embeddings, batch, done, skipped, failed):
    ids = [c[0] for c in batch]
    present = existing_ids(index, ids)
    fresh = [c for c in batch if c[0] not in present]
    skipped += len(batch) - len(fresh)
    if fresh:
        try:
            vectors = embed_with_retry(embeddings, [c[1] for c in fresh])
            index.upsert(vectors=[(c[0], vec, c[2]) for c, vec in zip(fresh, vectors)])
            done += len(fresh)
        except Exception as exc:
            failed += len(fresh)
            log("batch failed (%s: %s) - stopping here so the partial index stays usable"
                % (type(exc).__name__, str(exc)[:200]))
            traceback.print_exc()
            raise SystemExit(0)
    try:
        count = index.describe_index_stats().total_vector_count
    except Exception:
        count = -1
    log("progress: %d embedded, %d skipped, %d failed, index vectors=%s" % (done, skipped, failed, count))
    return done, skipped, failed


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        log("ingest stopped on an unexpected error; partial index is still queryable")
        raise SystemExit(0)
