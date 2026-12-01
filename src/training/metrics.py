"""
Metricas estruturadas de um treino: matriz de confusao e acerto por sinal.

O `classification_report` do sklearn e' texto, bom de ler mas impossivel de
desenhar. Este JSON vai para o Storage ao lado do modelo
(`<tipo>/<NOME>_group.metrics.json`) e o painel web mostra a matriz: com que
sinal o modelo confunde cada um.
"""

import json
from typing import Optional, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def build_metrics(y_true: Sequence, y_pred: Sequence, evaluated: bool,
                  note: Optional[str] = None) -> dict:
    """
    `evaluated`=False quando as amostras avaliadas sao as do proprio treino
    (sem holdout): a matriz mede memorizacao, e o painel avisa.
    """
    y_true = [str(v) for v in y_true]
    y_pred = [str(v) for v in y_pred]
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return {"evaluated": False, "labels": [], "matrix": [], "per_class": {}, "accuracy": None,
                "n": 0, "note": note}

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return {
        "evaluated": bool(evaluated),
        "n": len(y_true),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "labels": labels,
        # linhas = sinal verdadeiro, colunas = sinal previsto
        "matrix": matrix.astype(int).tolist(),
        "per_class": {
            label: {"precision": round(float(p), 4), "recall": round(float(r), 4),
                    "f1": round(float(f), 4), "support": int(s)}
            for label, p, r, f, s in zip(labels, precision, recall, f1, support)
        },
        "note": note,
    }


def metrics_storage_path(model_storage_path: str) -> str:
    """`static/X_group.joblib` -> `static/X_group.metrics.json`."""
    base = model_storage_path.rsplit(".", 1)[0]
    return f"{base}.metrics.json"


def upload_metrics(storage, model_storage_path: str, metrics: dict, logger=None) -> None:
    """Grava o JSON no bucket `models`. Falhar aqui nao derruba o treino."""
    path = metrics_storage_path(model_storage_path)
    try:
        try:
            storage.from_("models").remove([path])
        except Exception:
            pass
        storage.from_("models").upload(
            path=path,
            file=json.dumps(metrics).encode("utf-8"),
            file_options={"content-type": "application/json"},
        )
    except Exception as exc:
        if logger:
            logger.warning("[metrics] nao foi possivel gravar %s: %s", path, exc)
