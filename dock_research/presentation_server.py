"""Servidor rápido para apresentar artefatos existentes; só usa stdlib."""
from __future__ import annotations

import csv
import json
import mimetypes
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "experiments"


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def class_distribution():
    events_path = ROOT / "dados" / "eventos.csv"
    labels_path = ROOT / "dados" / "rotulos_eventos.csv"
    event_meta = {}
    active = {cut: set() for cut in (60, 90, 120, 180)}
    with events_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            entity, event, ts = int(row["entity_id"]), int(row["event_id"]), float(row["ts"])
            event_meta[event] = (entity, ts)
            for cut in active:
                if ts <= cut:
                    active[cut].add(entity)
    positives = {cut: set() for cut in active}
    with labels_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["is_fraud"] != "1":
                continue
            meta = event_meta.get(int(row["event_id"]))
            if meta is None:
                continue
            entity, ts = meta
            for cut in positives:
                if cut < ts <= cut + 30:
                    positives[cut].add(entity)
    rows = []
    for cut in active:
        n = len(active[cut])
        n1 = len(active[cut] & positives[cut])
        p = n1 / n if n else 0.0
        z = 1.959963984540054
        denom = 1 + z*z/n if n else 1
        center = (p + z*z/(2*n))/denom if n else 0
        margin = z*((p*(1-p)/n + z*z/(4*n*n))**0.5)/denom if n else 0
        rows.append({"cut": cut, "role": "treino" if cut in (60, 90) else ("validação" if cut == 120 else "teste final (já consultado)"),
                     "samples": n, "class_0": n-n1, "class_1": n1, "prevalence": p,
                     "wilson_low": max(0.0, center-margin), "wilson_high": min(1.0, center+margin)})
    by_cut = {r["cut"]: r for r in rows}
    train = [r for r in rows if r["cut"] in (60, 90)]
    val, test = by_cut[120], by_cut[180]
    train_n = sum(r["samples"] for r in train)
    return {"target": "y=1 se a entidade tem ≥1 fraude em (c, c+30]; y=0 caso contrário",
            "sample_unit": "entity × cutoff; a entidade aparece em mais de um corte",
            "maturity": "rótulo observável em c+51 (horizonte de 30 dias + confirmação de até 21 dias)",
            "test_already_opened": True, "rows": rows,
            "train": {"samples": train_n, "class_1": sum(r["class_1"] for r in train),
                      "prevalence": sum(r["class_1"] for r in train)/train_n if train_n else 0},
            "validation": {"samples": val["samples"], "class_1": val["class_1"], "prevalence": val["prevalence"]},
            "test": {"samples": test["samples"], "class_1": test["class_1"], "prevalence": test["prevalence"]}}


class Handler(BaseHTTPRequestHandler):
    server_version = "DockPresentation/1.0"
    _class_data = None

    def log_message(self, *_args):
        pass

    def send_bytes(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_json(self, value, status=200):
        self.send_bytes(status, json_bytes(value), "application/json; charset=utf-8")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        parsed = urlsplit(self.path)
        path, query = parsed.path, parse_qs(parsed.query)
        if path in ("/", "/original"):
            return self.file(ROOT / "site" / "index.html")
        if path == "/api/health":
            return self.send_json({"ok": True, "host": "127.0.0.1", "port": 8765, "read_only": True})
        if path == "/api/research":
            return self.send_json(read_json(OUT / "research.json", {"ready": False, "message": "Resultados ausentes."}))
        if path == "/api/class-distribution":
            if Handler._class_data is None:
                Handler._class_data = class_distribution()
            return self.send_json(Handler._class_data)
        if path == "/api/coles":
            folder = ROOT / "artifacts" / "coles-ptls-v1"
            return self.send_json({"progress": read_json(folder / "progress.json", {"status": "not_started", "completed": 0, "total": 162}),
                                   "summary": read_json(folder / "summary.json")})
        if path in ("/api/transformer-finetune", "/api/ssl-longrun"):
            folder = OUT / ("transformer-finetune" if "transformer" in path else "ssl-longrun-v1")
            return self.send_json({"progress": read_json(folder / "progress.json", {"status": "not_started", "completed": 0, "total": 0}),
                                   "summary": read_json(folder / "summary.json")})
        if path == "/api/explorer":
            kind, method = query.get("kind", ["full"])[0], query.get("method", ["pca"])[0]
            if kind not in ("full", "random") or method not in ("pca", "umap"):
                return self.send_json({"detail": "Projeção inválida"}, 400)
            data = read_json(OUT / f"explorer-{kind}-{method}.json")
            return self.send_json(data if data is not None else {"detail": "Projeção indisponível"}, 200 if data is not None else 404)
        if path.startswith("/api/entity/"):
            try:
                entity_id = int(path.rsplit("/", 1)[-1])
                cutoff = float(query.get("cutoff", ["120"])[0])
                if not 0 <= cutoff <= 180:
                    raise ValueError
            except ValueError:
                return self.send_json({"detail": "Entidade/corte inválido"}, 400)
            events = []
            with (ROOT / "dados" / "eventos.csv").open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if int(row["entity_id"]) == entity_id and float(row["ts"]) <= cutoff:
                        events.append({"entity_id": entity_id, "event_id": int(row["event_id"]), "ts": float(row["ts"]),
                                       "mcc": int(row["mcc"]), "merchant": int(row["merchant"]),
                                       "valor": float(row["valor"]), "canal": int(row["canal"])})
            events.sort(key=lambda row: (row["ts"], row["event_id"]))
            return self.send_json({"entity_id": entity_id, "cutoff": cutoff, "events": events})
        if path == "/api/neighbors":
            try:
                import numpy as np
                kind = query.get("kind", ["full"])[0]
                entity_id = int(query.get("entity_id", ["42"])[0])
                cutoff = int(query.get("cutoff", ["120"])[0])
                if kind not in ("full", "random") or cutoff not in (60, 90, 120):
                    raise ValueError
                saved = np.load(OUT / "embeddings" / f"{kind}-s0-development.npz")
                rows = np.flatnonzero(saved["corte"] == cutoff)
                selected = rows[saved["entity_id"][rows] == entity_id]
                if not len(selected):
                    return self.send_json({"detail": "Entidade ausente neste corte"}, 404)
                vectors = saved["Z"][rows].astype(float, copy=True)
                vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
                query_vector = saved["Z"][selected[0]].astype(float, copy=True)
                query_vector /= max(np.linalg.norm(query_vector), 1e-12)
                similarities = vectors @ query_vector
                order = np.argsort(-similarities, kind="stable")
                order = order[saved["entity_id"][rows[order]] != entity_id][:5]
                return self.send_json({"metric": "cosine in original 128-dimensional embedding, same cutoff, seed 0",
                                       "neighbors": [{"entity_id": int(saved["entity_id"][rows[i]]),
                                                      "cosine_similarity": float(similarities[i])} for i in order]})
            except (ValueError, FileNotFoundError):
                return self.send_json({"detail": "Vizinhos indisponíveis"}, 404)
        if path.startswith("/downloads/"):
            names = {"resultados.csv": ROOT / "resultados.csv", "embeddings.npz": ROOT / "embeddings.npz",
                     "coles_results.csv": ROOT / "artifacts" / "coles-ptls-v1" / "results.csv",
                     "coles_paired_comparisons.csv": ROOT / "artifacts" / "coles-ptls-v1" / "paired_comparisons.csv",
                     "coles_ptls_report.md": ROOT / "reports" / "COLES_PTLS.md"}
            file = names.get(unquote(path.removeprefix("/downloads/")))
            return self.file(file) if file and file.is_file() else self.send_json({"detail": "Arquivo indisponível"}, 404)
        if path.startswith("/assets/"):
            relative = unquote(path.removeprefix("/assets/"))
            file = (ROOT / "site" / relative).resolve()
            if ROOT / "site" not in file.parents:
                return self.send_json({"detail": "Caminho inválido"}, 404)
            return self.file(file)
        return self.send_json({"detail": "Não encontrado"}, 404)

    def file(self, path: Path):
        if not path.is_file():
            return self.send_json({"detail": "Arquivo indisponível"}, 404)
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript", "application/json"):
            content_type += "; charset=utf-8"
        self.send_bytes(200, path.read_bytes(), content_type)


if __name__ == "__main__":
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
        print("Apresentação aberta: http://127.0.0.1:8765/", flush=True)
        server.serve_forever()
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        print("A apresentação já está em execução em http://127.0.0.1:8765/")
