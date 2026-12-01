"""
Auditoria de um dataset inteiro: o veredito de cada amostra ja' gravada.

Usada pelo script `scripts/audit_dataset.py` e pela rota
`GET /collect/datasets/{id}/audit` (explorador de datasets do painel web).

Na API o resultado fica em cache por dataset, SEM as features: guardar os
vetores de ~7 mil amostras custaria dezenas de MB num servidor de 512 MB. A
rota busca as features so' das amostras da pagina pedida.
"""

import threading
import time
from collections import Counter, defaultdict
from typing import Callable, Dict, List, Optional

from src.validation import sample_validator as sv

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


class AuditCache:
    """Resultado da auditoria por dataset, recalculado quando expira ou e' invalidado."""

    def __init__(self, ttl: float = 600.0):
        self.ttl = ttl
        self._lock = threading.Lock()
        self._entries: Dict[str, tuple] = {}   # dataset_id -> (resultados, calculado_em)
        self._building: Dict[str, threading.Lock] = defaultdict(threading.Lock)

    def get(self, dataset_id: str, load: Callable[[], tuple]) -> tuple:
        """
        (resultados ordenados, calculado_em). `load()` devolve (rows, kind) e
        so' roda quando nao ha' cache valido; duas requisicoes simultaneas do
        mesmo dataset calculam uma vez so'.
        """
        with self._building[dataset_id]:
            with self._lock:
                entry = self._entries.get(dataset_id)
            if entry and time.time() - entry[1] < self.ttl:
                return entry
            rows, kind = load()
            results = sort_worst_first(audit_rows(rows, kind))
            del rows  # as features nao ficam em memoria
            entry = (results, time.time())
            with self._lock:
                self._entries[dataset_id] = entry
            return entry

    def invalidate(self, dataset_id: Optional[str] = None) -> None:
        with self._lock:
            if dataset_id is None:
                self._entries.clear()
            else:
                self._entries.pop(dataset_id, None)


audit_cache = AuditCache()
