"""
Treina um modelo de TESTE sem publicar nada.

Le as amostras dos datasets no Supabase (somente leitura), junta as amostras
locais geradas por `import_video.py --json` e roda o MESMO treino da producao
(`TrainingService`), com um banco em memoria no lugar do Supabase. Os modelos
ficam em `models/experimental/`; o app e o servidor nao os enxergam.

    python scripts/import_video.py video.mp4 --tipo static --sinal "TE AMO" \
        --dataset X --espelhado --json teamo.json
    python scripts/train_experiment.py --modelo TESTE-VIDEO \
        --datasets ALFABETO_HOLISTICO BASICO_HOLISTICO --extra teamo.json

Use o ambiente de treino (requirements-train.txt): o modelo estatico e' um
pickle do scikit-learn.
"""
import argparse
import json
import logging
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "models" / "experimental"
DYNAMIC_MIN_SIZE = 600   # estatico tem ate' 269 valores; sequencia tem 1950+


class _Query:
    def __init__(self, rows):
        self.rows, self.window, self.inserted = rows, None, None

    def select(self, *a, **k):
        return self

    def order(self, *a, **k):
        return self

    def eq(self, column, value):
        self.rows = [r for r in self.rows if r.get(column) == value]
        return self

    def in_(self, column, values):
        self.rows = [r for r in self.rows if r.get(column) in values]
        return self

    def range(self, start, end):
        self.window = (start, end + 1)
        return self

    def insert(self, row):
        self.inserted = [{**row, "id": f"local-{row.get('type', 'job')}"}]
        return self

    def update(self, _values):
        return self

    def execute(self):
        if self.inserted is not None:
            return SimpleNamespace(data=self.inserted)
        rows = self.rows[slice(*self.window)] if self.window else self.rows
        return SimpleNamespace(data=rows)


class MemorySupabase:
    """So' o suficiente para o TrainingService rodar sem tocar no banco real."""

    def __init__(self, datasets, samples):
        self.tables = {"datasets": datasets, "samples": samples, "models": [], "training_jobs": []}
        self.storage = self

    def table(self, name):
        return _Query(list(self.tables[name]))

    def from_(self, _bucket):
        return self

    def remove(self, _paths):
        return None

    def upload(self, **_kwargs):
        return None


def fetch_samples(datasets):
    """Leitura real das amostras. Devolve (datasets, amostras)."""
    from src.core.pagination import fetch_all
    from src.core.supabase_client import supabase

    rows = supabase.table("datasets").select("id, name, type").execute().data
    by_name = {r["name"].casefold(): r for r in rows}
    chosen, samples = [], []
    for name in datasets:
        ds = by_name.get(name.casefold())
        if not ds:
            sys.exit(f"Dataset nao encontrado: {name}")
        chosen.append(ds)
        samples += fetch_all(
            lambda: supabase.table("samples")
            .select("id, dataset_id, label, features, user_id, created_at")
            .eq("dataset_id", ds["id"]),
            page_size=100 if ds["type"] == "dynamic" else 1000,
        )
    return chosen, samples


def extra_samples(paths, datasets):
    """Amostras locais, atribuidas ao dataset do mesmo tipo."""
    ids = {d["type"]: d["id"] for d in datasets}
    rows, start = [], datetime.now(timezone.utc)
    for n, path in enumerate(paths):
        for i, row in enumerate(json.loads(Path(path).read_text(encoding="utf-8"))):
            kind = "dynamic" if len(row["features"]) >= DYNAMIC_MIN_SIZE else "static"
            if kind not in ids:
                sys.exit(f"{path}: amostras do tipo {kind}, mas nenhum dataset desse tipo foi escolhido.")
            rows.append({
                "id": f"video-{n}-{i}", "dataset_id": ids[kind], "label": row["label"],
                "features": row["features"], "user_id": f"video-{n}",
                "created_at": (start + timedelta(seconds=0.2 * i)).isoformat(),
            })
    return rows


def train(datasets, samples, model_name, out_dir=OUT_DIR):
    from src.services import training_service as ts

    real = ts.supabase
    ts.supabase = MemorySupabase(datasets, samples)
    try:
        service = ts.TrainingService()
        result = service.train_model([d["id"] for d in datasets], model_name)
    finally:
        ts.supabase = real

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for detail in result.get("details", []):
        if detail.get("status") != "completed":
            print(f"[{detail.get('type')}] FALHOU: {detail.get('error')}")
            continue
        suffix = ".joblib" if detail["type"] == "static" else ".pt"
        source = Path(ts._MODEL_TMP_DIR) / f"{model_name.upper()}_{detail['type']}{suffix}"
        target = out_dir / source.name
        shutil.copy2(source, target)
        print(f"[{detail['type']}] acuracia no teste interno: {detail.get('accuracy')}  -> {target}")
    return result


def main():
    ap = argparse.ArgumentParser(description="Treina um modelo de teste sem publicar.")
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="JSONs do import_video.py")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    datasets, samples = fetch_samples(args.datasets)
    extra = extra_samples(args.extra, datasets)
    print(f"{len(samples)} amostras do banco + {len(extra)} de video")
    train(datasets, samples + extra, args.modelo)


if __name__ == "__main__":
    main()
