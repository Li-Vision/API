"""Metricas estruturadas do treino (matriz de confusao para o painel web)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.metrics import build_metrics, metrics_storage_path, upload_metrics  # noqa: E402


def test_matriz_linhas_verdadeiro_colunas_previsto():
    m = build_metrics(["A", "A", "B", "B", "C"], ["A", "B", "B", "B", "A"], evaluated=True)
    assert m["labels"] == ["A", "B", "C"]
    assert m["matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert m["accuracy"] == 3 / 5
    assert m["per_class"]["B"]["recall"] == 1.0
    assert m["per_class"]["C"]["support"] == 1
    assert m["evaluated"] is True


def test_sem_amostras_nao_quebra():
    m = build_metrics([], [], evaluated=False)
    assert m["labels"] == [] and m["accuracy"] is None


def test_caminho_do_json_fica_ao_lado_do_modelo():
    assert metrics_storage_path("static/LIBRAS_group.joblib") == "static/LIBRAS_group.metrics.json"
    assert metrics_storage_path("dynamic/LIBRAS_group.pt") == "dynamic/LIBRAS_group.metrics.json"


def test_falha_no_storage_nao_derruba_o_treino():
    class Broken:
        def from_(self, bucket):
            raise RuntimeError("storage fora do ar")

    upload_metrics(Broken(), "static/X_group.joblib", {"labels": []})  # nao levanta
