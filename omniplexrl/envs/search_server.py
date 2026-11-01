#!/usr/bin/env python3

import os
import json
import time
import pickle
import re
import logging
import argparse
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import multiprocessing as mp
from queue import Empty, Full
import signal
import sys
import threading
import hashlib
from collections import deque, defaultdict

import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
uvicorn_logger = logging.getLogger("uvicorn.access")
uvicorn_logger.disabled = True

MODEL_NAME = os.environ.get('EMBEDDING_MODEL_PATH', 'Qwen/Qwen3-Embedding-4B')
CORPUS_DATASET = "Tevatron/browsecomp-plus-corpus"
CORPUS_EMBEDDING_DATASET = "<user>/browsecomp-plus"
CORPUS_EMBEDDING_FILE = "corpus_embeddings.pkl"
CORPUS_FORMAT = "hf"


def _source_identity(value: str) -> Dict[str, Any]:
    path = Path(value).expanduser()
    if path.is_file():
        stat = path.stat()
        return {
            "path": str(path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    if path.is_dir():
        files = []
        for child in sorted(path.rglob("*.parquet")):
            stat = child.stat()
            files.append({
                "path": str(child.relative_to(path)),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })
        return {"path": str(path.resolve()), "files": files}
    return {"name": value}


def build_index_identity() -> str:
    payload = {
        "model": MODEL_NAME,
        "corpus_format": CORPUS_FORMAT,
        "corpus": _source_identity(CORPUS_DATASET),
        "embedding_dataset": CORPUS_EMBEDDING_DATASET,
        "embedding_file": _source_identity(CORPUS_EMBEDDING_FILE),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

@dataclass
class SearchRequest:
    query: str
    k: int = 20
    request_id: str = None


@dataclass
class SearchBatch:
    requests: List[SearchRequest]


@dataclass
class EmbedRequest:
    texts: List[str]
    request_id: str = None


@dataclass
class EmbedBatch:
    requests: List[EmbedRequest]


class QueryRequest(BaseModel):
    query: str
    k: int = 20

class OpenRequest(BaseModel):
    docid: Optional[str] = None
    url: Optional[str] = None


class EmbedRequestBody(BaseModel):
    texts: List[str]


class EmbedResponse(BaseModel):
    embeddings: List[List[float]]
    took_ms: float


class QueryResponse(BaseModel):
    results: List[Dict[str, Any]]
    took_ms: float


class FastMetricsTracker:

    def __init__(self):
        self.request_count = 0
        self.total_time = 0.0
        self.max_time = 0.0
        self.last_reset = time.time()
        self.lock = threading.Lock()

    def record_request(self, process_time_ms: float):
        with self.lock:
            self.request_count += 1
            self.total_time += process_time_ms
            self.max_time = max(self.max_time, process_time_ms)

    def get_stats_and_reset(self):
        with self.lock:
            if self.request_count == 0:
                return 0, 0.0, 0.0

            avg_time = self.total_time / self.request_count
            stats = (self.request_count, avg_time, self.max_time)

            self.request_count = 0
            self.total_time = 0.0
            self.max_time = 0.0
            self.last_reset = time.time()

            return stats


def last_token_pool(last_hidden_states, attention_mask):
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def get_detailed_instruct(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nQuery:{query}'


def keep_first_n_words(text: str, n: int = 1000) -> str:
    if not text:
        return ""
    count = 0
    for m in re.finditer(r'\S+', text):
        count += 1
        if count == n:
            return text[:m.end()] + '\n[Document is truncated.]'
    return text


def load_corpus():
    if CORPUS_FORMAT == "jsonl":
        return _load_corpus_jsonl(CORPUS_DATASET)
    else:
        return _load_corpus_hf(CORPUS_DATASET)


def _load_corpus_hf(dataset_name: str):
    corpus_path = Path(dataset_name).expanduser()
    if corpus_path.is_dir():
        parquet_files = sorted(str(path) for path in corpus_path.rglob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No parquet shards found under {corpus_path}")
        print(f"Loading corpus from {len(parquet_files)} local parquet shards: {corpus_path}...")
        ds = load_dataset("parquet", data_files=parquet_files, split="train")
    else:
        revision = os.getenv("CORPUS_DATASET_REVISION")
        print(f"Loading corpus dataset from HuggingFace: {dataset_name}@{revision or 'main'}...")
        ds = load_dataset(dataset_name, split='train', revision=revision)
    docid_to_text = {row["docid"]: {
        'raw': keep_first_n_words(row["text"], 15000),
        'content': keep_first_n_words(row["text"], 1000),
        'url': row['url'],
        'docid': row['docid']
    } for row in ds}
    url_to_docid = {row["url"]: row['docid'] for row in ds}
    print(f"Loaded {len(docid_to_text)} documents")
    return docid_to_text, url_to_docid


def _load_corpus_jsonl(jsonl_path: str):
    print(f"Loading corpus from local JSONL: {jsonl_path}...")
    docid_to_text = {}
    url_to_docid = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line.strip())
            did = str(row["docid"])
            docid_to_text[did] = {
                'raw': keep_first_n_words(row["text"], 15000),
                'content': keep_first_n_words(row["text"], 1000),
                'url': row.get('url', ''),
                'docid': did,
            }
            if row.get('url'):
                url_to_docid[row['url']] = did
    print(f"Loaded {len(docid_to_text)} documents from JSONL")
    return docid_to_text, url_to_docid


def encode_corpus():
    if os.path.isfile(CORPUS_EMBEDDING_FILE):
        print(f"Loading corpus embeddings from local file: {CORPUS_EMBEDDING_FILE}...")
        with open(CORPUS_EMBEDDING_FILE, 'rb') as f:
            return pickle.load(f)

    from huggingface_hub import hf_hub_download

    print(f"Downloading corpus embeddings from {CORPUS_EMBEDDING_DATASET}...")
    embeddings_path = hf_hub_download(
        repo_id=CORPUS_EMBEDDING_DATASET,
        filename=CORPUS_EMBEDDING_FILE,
        repo_type="dataset"
    )
    print(f"Loading corpus embeddings from {embeddings_path}...")
    with open(embeddings_path, 'rb') as f:
        return pickle.load(f)


def high_speed_batcher(
    request_queue: mp.Queue,
    batch_queue: mp.Queue,
    max_batch_size: int = 512,
    batch_timeout: float = 0.005,
    embed_max_texts: int = 32,
):

    search_requests = []
    embed_requests = []
    last_flush_time = time.time()

    def _flush(force: bool = False):
        nonlocal search_requests, embed_requests, last_flush_time
        now = time.time()
        if force or search_requests and (len(search_requests) >= max_batch_size or
                                         (now - last_flush_time) >= batch_timeout):
            if search_requests:
                try:
                    batch_queue.put_nowait(SearchBatch(requests=search_requests))
                except Full:
                    pass
                search_requests = []
        if force or embed_requests and (len(embed_requests) >= max_batch_size or
                                        sum(len(req.texts or []) for req in embed_requests) >= embed_max_texts or
                                        (now - last_flush_time) >= batch_timeout):
            if embed_requests:
                try:
                    batch_queue.put_nowait(EmbedBatch(requests=embed_requests))
                except Full:
                    pass
                embed_requests = []
        last_flush_time = now

    while True:
        try:
            request = request_queue.get(timeout=batch_timeout)

            if request is None:
                _flush(force=True)
                break

            if isinstance(request, EmbedRequest):
                pending_texts = sum(
                    len(req.texts or []) for req in embed_requests
                )
                incoming_texts = len(request.texts or [])
                if embed_requests and pending_texts + incoming_texts > embed_max_texts:
                    try:
                        batch_queue.put_nowait(EmbedBatch(requests=embed_requests))
                    except Full:
                        pass
                    embed_requests = []
                    last_flush_time = time.time()
                embed_requests.append(request)
            else:
                search_requests.append(request)

            _flush(force=False)

        except Empty:
            _flush(force=False)
            continue

        except Full:
            search_requests = []
            embed_requests = []
            last_flush_time = time.time()
            continue

        except Exception:
            search_requests = []
            embed_requests = []
            last_flush_time = time.time()


def optimized_worker(gpu_id: int, batch_queue: mp.Queue, result_queue: mp.Queue,
                     corpus_data: Dict):
    try:
        if os.environ.get("SEARCH_DEVICE", "cuda") == "cpu":
            device = torch.device("cpu")
        else:
            torch.cuda.set_device(gpu_id)
            device = torch.device(f"cuda:{gpu_id}")

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side='left')
        model = AutoModel.from_pretrained(MODEL_NAME, dtype=(torch.bfloat16 if os.environ.get("SEARCH_DEVICE","cuda")!="cpu" else torch.float32),
                                          attn_implementation=("flash_attention_2" if device.type == "cuda" else "sdpa")).to(device)
        model.eval()

        corpus_embeddings = corpus_data['embeddings'].to(device)
        if device.type == 'cpu':
            corpus_embeddings = corpus_embeddings.float()
        corpus_docids = corpus_data['docids']
        task_description = 'Given a web search query, retrieve relevant passages that answer the query'

        print(f"Worker {gpu_id}: Ready")

        while True:
            try:
                batch = batch_queue.get(timeout=0.01)

                if batch is None:
                    break

                if isinstance(batch, EmbedBatch):
                    fast_embed_batch(batch, tokenizer, model, device, result_queue)
                    continue

                fast_process_batch(batch, tokenizer, model, device,
                                   corpus_embeddings, corpus_docids, task_description, result_queue)

            except Empty:
                continue
            except Exception as e:
                print(f"Worker {gpu_id} error: {e}")

    except Exception as e:
        print(f"Worker {gpu_id} init error: {e}")


def fast_embed_batch(batch: EmbedBatch, tokenizer, model, device, result_queue):
    try:
        all_texts = []
        counts = []
        for req in batch.requests:
            texts = req.texts or []
            all_texts.extend(texts)
            counts.append(len(texts))

        if not all_texts:
            for req in batch.requests:
                result_queue.put({
                    'request_id': req.request_id,
                    'embeddings': [],
                    'status': 'success',
                })
            return

        batch_dict = tokenizer(all_texts, padding=True, truncation=True,
                               max_length=512, return_tensors="pt")
        batch_dict = {k: v.to(device) for k, v in batch_dict.items()}

        with torch.no_grad():
            outputs = model(**batch_dict)
            embeddings = last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
            embeddings = F.normalize(embeddings, p=2, dim=1)

        embeddings_cpu = embeddings.to(torch.float32).cpu().tolist()

        idx = 0
        for req, cnt in zip(batch.requests, counts):
            vecs = embeddings_cpu[idx:idx + cnt]
            idx += cnt
            result_queue.put({
                'request_id': req.request_id,
                'embeddings': vecs,
                'status': 'success',
            })

    except Exception as e:
        for req in batch.requests:
            result_queue.put({
                'request_id': req.request_id,
                'embeddings': [],
                'status': 'error',
                'error': str(e),
            })


def fast_process_batch(batch: SearchBatch, tokenizer, model, device,
                       corpus_embeddings, corpus_docids, task_description, result_queue):
    try:
        queries = [get_detailed_instruct(task_description, req.query) for req in batch.requests]

        batch_dict = tokenizer(queries, padding=True, truncation=True, max_length=8192, return_tensors="pt")
        batch_dict = {k: v.to(device) for k, v in batch_dict.items()}

        with torch.no_grad():
            outputs = model(**batch_dict)
            query_embeddings = last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
            query_embeddings = F.normalize(query_embeddings, p=2, dim=1)
            similarities = torch.mm(query_embeddings, corpus_embeddings.T)

        for i, request in enumerate(batch.requests):
            scores, indices = torch.topk(similarities[i], k=min(request.k, len(corpus_docids)))

            results = []
            for score, idx in zip(scores.cpu().tolist(), indices.cpu().tolist()):
                results.append({'docid': corpus_docids[idx], 'score': float(score)})

            result_queue.put({
                'request_id': request.request_id,
                'results': results,
                'status': 'success'
            })

    except Exception as e:
        for request in batch.requests:
            result_queue.put({
                'request_id': request.request_id,
                'results': [],
                'status': 'error',
                'error': str(e)
            })


class HighThroughputSearchServer:
    def __init__(
        self,
        num_gpus: int = 8,
        max_batch_size: int = 512,
        batch_timeout: float = 0.005,
        embed_max_texts: int = 32,
    ):

        self.request_queue = mp.Queue(maxsize=20000)
        self.batch_queue = mp.Queue(maxsize=1000)
        self.result_queue = mp.Queue(maxsize=20000)

        self.pending_requests = {}
        self.metrics = FastMetricsTracker()

        self.docid_to_text, self.url_to_docid = load_corpus()

        self.corpus_data = encode_corpus()
        self.index_identity = build_index_identity()

        self.batcher = mp.Process(target=high_speed_batcher,
                                  args=(self.request_queue, self.batch_queue,
                                        max_batch_size, batch_timeout,
                                        embed_max_texts))
        self.batcher.start()

        self.workers = []
        for gpu_id in range(num_gpus):
            worker = mp.Process(target=optimized_worker,
                                args=(gpu_id, self.batch_queue, self.result_queue, self.corpus_data))
            worker.start()
            self.workers.append(worker)

        print(f"🚀 Started {num_gpus} workers with max_batch_size={max_batch_size}")

        self.result_thread = threading.Thread(target=self._fast_collect_results, daemon=True)
        self.result_thread.start()

        self.metrics_thread = threading.Thread(target=self._simple_metrics, daemon=True)
        self.metrics_thread.start()

    def _fast_collect_results(self):
        while True:
            try:
                result = self.result_queue.get(timeout=0.1)
                request_id = result['request_id']

                if request_id in self.pending_requests:
                    future = self.pending_requests.pop(request_id)
                    future.set_result(result)

            except Empty:
                continue
            except Exception:
                continue

    def _simple_metrics(self):
        while True:
            try:
                time.sleep(10.0)
                req_count, avg_time, max_time = self.metrics.get_stats_and_reset()
                if req_count > 0:
                    print(f"📊 10s: {req_count} req | {avg_time:.1f}ms avg | {max_time:.1f}ms max | "
                          f"Queues: {self.request_queue.qsize()}/{self.batch_queue.qsize()}/{self.result_queue.qsize()}")
            except Exception:
                continue

    async def search(self, query: str, k: int = 20) -> Dict:
        import asyncio
        import uuid

        start_time = time.time()
        request_id = str(uuid.uuid4())
        request = SearchRequest(query=query, k=k, request_id=request_id)

        loop = asyncio.get_event_loop()
        future = loop.create_future()
        self.pending_requests[request_id] = future

        try:
            self.request_queue.put_nowait(request)

            result = await asyncio.wait_for(future, timeout=300.0)

            process_time_ms = (time.time() - start_time) * 1000
            self.metrics.record_request(process_time_ms)

            return result

        except Full:
            self.pending_requests.pop(request_id, None)
            raise HTTPException(status_code=503, detail="Server overloaded")
        except asyncio.TimeoutError:
            self.pending_requests.pop(request_id, None)
            raise HTTPException(status_code=408, detail="Timeout")

    async def embed(self, texts: List[str]) -> Dict:
        import asyncio
        import uuid

        start_time = time.time()
        request_id = str(uuid.uuid4())
        request = EmbedRequest(texts=texts, request_id=request_id)

        loop = asyncio.get_event_loop()
        future = loop.create_future()
        self.pending_requests[request_id] = future

        try:
            self.request_queue.put_nowait(request)
            result = await asyncio.wait_for(future, timeout=300.0)
            process_time_ms = (time.time() - start_time) * 1000
            self.metrics.record_request(process_time_ms)
            return result
        except Full:
            self.pending_requests.pop(request_id, None)
            raise HTTPException(status_code=503, detail="Server overloaded")
        except asyncio.TimeoutError:
            self.pending_requests.pop(request_id, None)
            raise HTTPException(status_code=408, detail="Timeout")

    def shutdown(self):
        print("Shutting down...")

        self.request_queue.put(None)
        self.batcher.join(timeout=2.0)
        if self.batcher.is_alive():
            self.batcher.terminate()

        for _ in self.workers:
            self.batch_queue.put(None)

        for worker in self.workers:
            worker.join(timeout=2.0)
            if worker.is_alive():
                worker.terminate()


search_server: HighThroughputSearchServer = None

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
async def startup_event():
    global search_server
    detected_gpus = torch.cuda.device_count()
    num_gpus = int(os.getenv("NUM_GPUS", str(detected_gpus)))
    max_batch_size = int(os.getenv("MAX_BATCH_SIZE", "2048"))
    batch_timeout = float(os.getenv("BATCH_TIMEOUT", "0.005"))
    embed_max_texts = int(os.getenv("EMBED_MAX_TEXTS", "32"))

    print(
        f"🚀 Starting search server: {num_gpus} GPUs, batch={max_batch_size}, "
        f"embed_texts={embed_max_texts}, timeout={batch_timeout}s"
    )

    search_server = HighThroughputSearchServer(
        num_gpus=num_gpus,
        max_batch_size=max_batch_size,
        batch_timeout=batch_timeout,
        embed_max_texts=embed_max_texts,
    )


@app.on_event("shutdown")
async def shutdown_event():
    if search_server:
        search_server.shutdown()


@app.post("/search", response_model=QueryResponse)
async def search_endpoint(request: QueryRequest):
    start_time = time.time()
    result = await search_server.search(request.query, request.k)

    if result['status'] == 'error':
        raise HTTPException(status_code=500, detail=result.get('error', 'Error'))

    enriched_results = []
    for res in result['results']:
        text = 'Fetch document error.'
        url = 'ERROR'
        if res['docid'] in search_server.docid_to_text:
            text = search_server.docid_to_text.get(res['docid'])['content']
            url = search_server.docid_to_text.get(res['docid'])['url']
        enriched_results.append({
            'docid': res['docid'],
            'url': url,
            'text':text,
            'score': res['score']
        })

    return QueryResponse(results=enriched_results, took_ms=(time.time() - start_time) * 1000)


@app.post("/open", response_model=QueryResponse)
async def open_page(request: OpenRequest):
    start_time = time.time()
    docid = request.docid or (search_server.url_to_docid.get(request.url) if request.url else None)
    if not docid:
        return QueryResponse(
            results=[{'docid': docid, 'url': request.url, 'text': "Missing docid and url, or url not indexed."}],
            took_ms=(time.time() - start_time) * 1000
        )

    item = search_server.docid_to_text.get(docid)
    if not item:
        return QueryResponse(
            results=[{'docid': docid, 'url': request.url, 'text': "Document not found for given docid."}],
            took_ms=(time.time() - start_time) * 1000
        )

    enriched_results = [{
        'docid': docid,
        'url': item.get('url', request.url),
        'text': item.get('raw', item.get('text', "")),
    }]
    return QueryResponse(results=enriched_results, took_ms=(time.time() - start_time) * 1000)

@app.post("/embed", response_model=EmbedResponse)
async def embed_endpoint(request: EmbedRequestBody):
    start_time = time.time()
    if not request.texts:
        return EmbedResponse(embeddings=[], took_ms=0.0)
    result = await search_server.embed(request.texts)
    if result.get('status') == 'error':
        raise HTTPException(status_code=500, detail=result.get('error', 'Embedding error'))
    return EmbedResponse(
        embeddings=result.get('embeddings', []),
        took_ms=(time.time() - start_time) * 1000,
    )


_CLIP = {}
_CLIP_LOCK = threading.Lock()


def _clip_encode(paths: List[str]) -> List[List[float]]:
    from PIL import Image
    import open_clip
    with _CLIP_LOCK:
        if "model" not in _CLIP:
            dev = "cpu" if os.environ.get("SEARCH_DEVICE", "cuda") == "cpu" or not torch.cuda.is_available() else "cuda"
            model, _, pre = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
            _CLIP.update(model=model.eval().to(dev), pre=pre, dev=dev)
            logger.info(f"CLIP ViT-L-14 loaded for /embed_image on {dev}")
        model, pre, dev = _CLIP["model"], _CLIP["pre"], _CLIP["dev"]
        batch = []
        for pth in paths:
            try:
                batch.append(pre(Image.open(pth).convert("RGB")))
            except Exception as e:
                logger.warning(f"/embed_image: cannot open {pth!r}: {e!r}")
                batch.append(torch.zeros(3, 224, 224))
        with torch.no_grad():
            v = model.encode_image(torch.stack(batch).to(dev)).float()
            v = torch.nn.functional.normalize(v, dim=-1)
        return v.cpu().tolist()


class ImageEmbedRequest(BaseModel):
    paths: List[str]


@app.post("/embed_image")
async def embed_image(request: ImageEmbedRequest):
    if not request.paths:
        return {"embeddings": []}
    paths = request.paths[:64]
    import asyncio as _aio
    embs = await _aio.get_event_loop().run_in_executor(None, _clip_encode, paths)
    return {"embeddings": embs}


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "workers": len(search_server.workers) if search_server else 0,
        "index_identity": search_server.index_identity if search_server else None,
    }


@app.get("/stats")
async def get_stats():
    if not search_server:
        return {"error": "Not initialized"}

    return {
        "corpus_size": len(search_server.docid_to_text),
        "num_workers": len(search_server.workers),
        "embedding_model": MODEL_NAME,
        "embedding_shape": list(search_server.corpus_data["embeddings"].shape),
        "embedding_file": str(Path(CORPUS_EMBEDDING_FILE).expanduser().resolve()),
        "queue_sizes": {
            "requests": search_server.request_queue.qsize(),
            "batches": search_server.batch_queue.qsize(),
            "results": search_server.result_queue.qsize()
        },
        "pending": len(search_server.pending_requests)
    }


def signal_handler(sig, frame):
    if search_server:
        search_server.shutdown()
    sys.exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=MODEL_NAME)
    parser.add_argument('--corpus', type=str, default=CORPUS_DATASET,
                        help='HuggingFace dataset name or local JSONL path')
    parser.add_argument('--corpus-format', type=str, default=CORPUS_FORMAT,
                        choices=['hf', 'jsonl'],
                        help='Corpus format: "hf" for HuggingFace, "jsonl" for local file')
    parser.add_argument('--corpus-embedding-dataset', type=str, default=CORPUS_EMBEDDING_DATASET)
    parser.add_argument('--corpus-embedding-file', type=str, default=CORPUS_EMBEDDING_FILE)
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()

    MODEL_NAME = args.model
    CORPUS_DATASET = args.corpus
    CORPUS_FORMAT = args.corpus_format
    CORPUS_EMBEDDING_DATASET = args.corpus_embedding_dataset
    CORPUS_EMBEDDING_FILE = args.corpus_embedding_file


    uvicorn.run(app, host=args.host, port=args.port, workers=1, access_log=False)
