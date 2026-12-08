"""
Grava as amostras de um video pelo MESMO caminho da coleta do app: integridade,
fila de validacao e quarentena (ver `CollectionService`).
"""
import time
from typing import Optional

from src.data_collection import holistic_features as hf
from src.data_collection.video_samples import KIND_STATIC, VideoPlan
from src.services.collection_queue import collection_queue
from src.services.collection_service import CollectionService


def dataset_conflict(dataset_name: str, kind: str, holistic: bool) -> Optional[str]:
    """Mensagem de erro se o dataset ja' existe com outro tipo ou formato."""
    from src.core.supabase_client import supabase

    rows = (supabase.table("datasets").select("type, feature_schema")
            .eq("name", dataset_name.upper()).execute().data)
    if not rows:
        return None
    schema = hf.SCHEMA_HOLISTIC_V1 if holistic else hf.SCHEMA_HANDS_V1
    if rows[0]["type"] != kind:
        return f"O dataset '{dataset_name.upper()}' é do tipo '{rows[0]['type']}', não '{kind}'."
    if rows[0].get("feature_schema") and rows[0]["feature_schema"] != schema:
        return f"O dataset '{dataset_name.upper()}' é '{rows[0]['feature_schema']}', não '{schema}'."
    return None


def save_plan(plan: VideoPlan, kind: str, label: str, dataset_name: str,
              user_id: Optional[str] = None, wait_seconds: float = 25.0) -> dict:
    """
    Enfileira cada amostra e espera os vereditos por ate' `wait_seconds`.

    Devolve contagens: accepted, suspect (foi para a quarentena), rejected,
    error e pending (a fila ainda esta' processando).
    """
    service = CollectionService()  # sessao dinamica propria, nao a compartilhada
    counts = {"accepted": 0, "suspect": 0, "rejected": 0, "error": 0, "pending": 0}
    tickets, errors = [], []

    def take(result: dict) -> None:
        if result.get("ticket_id"):
            tickets.append(result["ticket_id"])
        elif not result.get("ok"):
            counts["rejected" if result.get("status") == "rejected" else "error"] += 1
            errors.append(result.get("error") or "falha desconhecida")

    for sample in plan.samples:
        if kind == KIND_STATIC:
            take(service.collect_static(label, sample[0], dataset_name, user_id))
            continue
        service.collect_dynamic_start(label, dataset_name, user_id)
        result = {}
        for frame in sample:
            result = service.collect_dynamic_frame(frame)
            if not result.get("ok"):
                break
        take(result)

    deadline = time.monotonic() + wait_seconds
    for ticket_id in tickets:
        ticket = collection_queue.wait(ticket_id, max(0.0, deadline - time.monotonic())) or {}
        status = ticket.get("status")
        counts[status if status in counts else "pending"] += 1

    return {**counts, "errors": sorted(set(errors))[:5]}
