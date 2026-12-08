"""
Auditoria de um dataset inteiro: o veredito de cada amostra ja' gravada.

Usada pelo script `scripts/audit_dataset.py` e pela rota
`GET /collect/datasets/{id}/audit` (explorador de datasets do painel web).

Na API o calculo roda em SEGUNDO PLANO (leva minutos no servidor gratuito) e o
resultado fica guardado por dataset, em memoria e num bucket privado, para
sobreviver a quando o servidor dorme. Vai SEM as features: guardar os vetores de
~7 mil amostras custaria dezenas de MB num servidor de 512 MB. A rota busca as
features so' das amostras da pagina pedida.
"""

import gzip
import json
import logging
import threading
import time
from collections import Counter, defaultdict
from typing import Callable, Dict, List, Optional

from src.validation import sample_validator as sv

logger = logging.getLogger(__name__)

REVIEWED_MESSAGE = "Revisada e mantida por um admin."
_ERROR_RETRY_SECONDS = 60.0

_STATUS_ORDER = {sv.STATUS_REJECTED: 0, sv.STATUS_SUSPECT: 1, sv.STATUS_ACCEPTED: 2}


def audit_rows(rows, kind: str, cfg: Optional[sv.ValidationConfig] = None, model_check=None) -> List[dict]:
    """
    Veredito de cada linha {"id", "label", "features", ...} contra o resto do
    dataset. Logica pura (sem banco).
    """
    cfg = cfg or sv.ValidationConfig()
    ref = sv.DatasetReference.from_rows(rows, kind, cfg=cfg)
    results = []
    for row in rows:
        label = str(row["label"])
        verdict = sv.validate(row["features"], label, kind, reference=ref,
                              model_check=model_check, cfg=cfg)
        sim = verdict.scores.get("similarity") or {}
        results.append({
            "id": row.get("id"),
            "label": label,
            "user_id": row.get("user_id"),
            "created_at": row.get("created_at"),
            "z_own": sim.get("z_own"),
            "nearest_label": sim.get("nearest_label"),
            **verdict.to_dict(),
        })
    return results


def summarize(results) -> Dict[str, Dict[str, int]]:
    """sinal -> {total, accepted, suspect, rejected}."""
    per = defaultdict(Counter)
    for r in results:
        per[r["label"]][r["status"]] += 1
    return {
        label: {"total": sum(c.values()), "accepted": c[sv.STATUS_ACCEPTED],
                "suspect": c[sv.STATUS_SUSPECT], "rejected": c[sv.STATUS_REJECTED]}
        for label, c in sorted(per.items())
    }


def sort_worst_first(results) -> List[dict]:
    """Rejeitadas, depois suspeitas, depois aceitas; dentro de cada, maior z primeiro."""
    return sorted(results, key=lambda r: (_STATUS_ORDER.get(r["status"], 3), -(r.get("z_own") or 0.0)))


def quarantine_item(dataset_id: str, kind: str, result: dict, row: dict) -> dict:
    """Linha de `samples_quarantine` para uma amostra reprovada na auditoria."""
    item = {
        "dataset_id": dataset_id,
        "label": result["label"],
        "kind": kind,
        "features": row["features"],
        "reasons": result["reasons"],
        # Id e data originais voltam junto se o admin aprovar.
        "scores": {**result["scores"], "audit_status": result["status"],
                   "original_sample_id": result["id"],
                   "original_created_at": row.get("created_at")},
    }
    if row.get("user_id"):
        item["user_id"] = row["user_id"]
    return item


class SupabaseAuditStore:
    """Guarda a auditoria num bucket PRIVADO. Falhas so' desligam a persistencia."""

    BUCKET = "audit"

    def load(self, dataset_id: str) -> Optional[dict]:
        try:
            from src.core.supabase_client import supabase
            raw = supabase.storage.from_(self.BUCKET).download(f"{dataset_id}.json.gz")
            return json.loads(gzip.decompress(raw))
        except Exception:
            return None  # ainda nao existe

    def save(self, dataset_id: str, document: dict) -> None:
        try:
            from src.core.supabase_client import supabase
            data = gzip.compress(json.dumps(document, default=str).encode("utf-8"))

            def upload():
                supabase.storage.from_(self.BUCKET).upload(
                    path=f"{dataset_id}.json.gz", file=data,
                    file_options={"content-type": "application/gzip", "upsert": "true"})

            try:
                upload()
            except Exception:
                supabase.storage.create_bucket(self.BUCKET, options={"public": False})
                upload()
        except Exception as exc:
            logger.warning("[audit] nao foi possivel guardar a auditoria de %s: %s", dataset_id, exc)


def _background(job: Callable[[], None]) -> None:
    threading.Thread(target=job, name="dataset-audit", daemon=True).start()


class AuditCache:
    """
    Ultima auditoria de cada dataset, recalculada em segundo plano.

    `signature` resume o conteudo do dataset (quantidade e data da amostra mais
    nova). Quando muda, o resultado antigo continua sendo mostrado enquanto o
    novo e' calculado.
    """

    def __init__(self, store=None, spawn: Callable = _background):
        self.store = store
        self._spawn = spawn
        self._lock = threading.RLock()
        self._compute_lock = threading.Lock()  # um calculo por vez (memoria)
        self._entries: Dict[str, dict] = {}
        self._reviewed: Dict[str, set] = {}
        self._version: Dict[str, int] = defaultdict(int)
        self._running: set = set()
        self._errors: Dict[str, tuple] = {}

    def _entry(self, dataset_id: str) -> Optional[dict]:
        with self._lock:
            if dataset_id in self._entries or self.store is None:
                return self._entries.get(dataset_id)
        document = self.store.load(dataset_id)
        with self._lock:
            if document and dataset_id not in self._entries:
                self._reviewed.setdefault(dataset_id, set()).update(document.pop("reviewed", []))
                self._entries[dataset_id] = document
            return self._entries.get(dataset_id)

    def _save(self, dataset_id: str) -> None:
        with self._lock:
            entry = self._entries.get(dataset_id)
            if self.store is None or entry is None:
                return
            document = {**entry, "reviewed": sorted(self._reviewed.get(dataset_id, ()))}
        self.store.save(dataset_id, document)

    def _apply_reviewed(self, dataset_id: str, results: List[dict]) -> List[dict]:
        reviewed = self._reviewed.get(dataset_id, set())
        info = {"code": "reviewed", "message": REVIEWED_MESSAGE, "severity": "info"}
        return [{**r, "status": sv.STATUS_ACCEPTED, "reasons": [info]}
                if r["id"] in reviewed and r["status"] != sv.STATUS_ACCEPTED else r
                for r in results]

    def fetch(self, dataset_id: str, signature: str, load: Callable[[], tuple]) -> tuple:
        """
        (entrada | None, calculando?, erro | None), sem esperar o calculo.
        `load()` devolve (rows, kind) e roda em segundo plano.
        """
        entry = self._entry(dataset_id)
        if entry is None or entry["stale"] or entry["signature"] != signature:
            self._start(dataset_id, signature, load)
        with self._lock:
            error = self._errors.get(dataset_id)
            return (self._entries.get(dataset_id), dataset_id in self._running,
                    error[0] if error else None)

    def _start(self, dataset_id: str, signature: str, load: Callable[[], tuple]) -> None:
        with self._lock:
            error = self._errors.get(dataset_id)
            if dataset_id in self._running or (error and time.time() - error[1] < _ERROR_RETRY_SECONDS):
                return
            self._errors.pop(dataset_id, None)
            self._running.add(dataset_id)

        def job():
            try:
                with self._compute_lock:
                    with self._lock:
                        version = self._version[dataset_id]
                    rows, kind = load()
                    results = sort_worst_first(audit_rows(rows, kind))
                    del rows  # as features nao ficam em memoria
                for r in results:
                    r.pop("user_id", None)
                with self._lock:
                    self._entries[dataset_id] = {
                        "results": sort_worst_first(self._apply_reviewed(dataset_id, results)),
                        "computed_at": time.time(),
                        "signature": signature,
                        # Mudou durante o calculo: recalcula na proxima consulta.
                        "stale": version != self._version[dataset_id],
                    }
                self._save(dataset_id)
            except Exception as exc:
                logger.exception("[audit] falha ao auditar o dataset %s", dataset_id)
                with self._lock:
                    self._errors[dataset_id] = (str(exc), time.time())
            finally:
                with self._lock:
                    self._running.discard(dataset_id)

        self._spawn(job)

    def remove(self, dataset_id: str, ids) -> None:
        """Tira amostras que sairam do dataset, sem esperar o recalculo."""
        self._entry(dataset_id)
        gone = set(ids)
        with self._lock:
            self._version[dataset_id] += 1
            entry = self._entries.get(dataset_id)
            if entry is None:
                return
            entry["results"] = [r for r in entry["results"] if r["id"] not in gone]
        self._save(dataset_id)

    def mark_reviewed(self, dataset_id: str, sample_id: str) -> None:
        """Um admin manteve a amostra: nao volta a ser apontada."""
        self._entry(dataset_id)
        with self._lock:
            self._reviewed.setdefault(dataset_id, set()).add(sample_id)
            entry = self._entries.get(dataset_id)
            if entry is not None:
                entry["results"] = self._apply_reviewed(dataset_id, entry["results"])
        self._save(dataset_id)

    def invalidate(self, dataset_id: Optional[str] = None) -> None:
        """O conteudo mudou: o resultado atual vale ate' o novo ficar pronto."""
        if dataset_id is not None:
            self._entry(dataset_id)
        with self._lock:
            ids = list(self._entries) if dataset_id is None else [dataset_id]
            for key in ids:
                self._version[key] += 1
                self._errors.pop(key, None)
                if key in self._entries:
                    self._entries[key]["stale"] = True
        for key in ids:
            self._save(key)


audit_cache = AuditCache(store=SupabaseAuditStore())
