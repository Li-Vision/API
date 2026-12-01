import logging
import os
import re
import tempfile
import time
import unicodedata
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import pandas as pd
from typing import Optional, Dict
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from src.core.supabase_client import supabase
from src.core.pagination import fetch_all
from src.data_collection import holistic_features as hf
from src.data_collection import hand_shape_features as hs
from src.training.static_trainer import train_hand_shape_classifier
from src.training.metrics import build_metrics, upload_metrics

logger = logging.getLogger(__name__)

# /tmp no Linux (Render); a pasta temporaria do usuario ao treinar no Windows.
_MODEL_TMP_DIR = os.path.join(tempfile.gettempdir(), "models")



def _oversample_minorities(X, y, floor=150, noise=0.02, seed=42):
    """
    Repete amostras das classes raras ate' `floor` (ou o tamanho da maior classe,
    se menor), com ruido gaussiano leve para as copias nao serem identicas.
    Retorna (X, y) no mesmo tipo recebido (DataFrame/Series).
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    counts = y.value_counts()
    target = min(int(counts.max()), floor)
    sigma = X.std(axis=0).fillna(0.0).to_numpy()

    parts_x, parts_y = [X], [y]
    for label, n in counts.items():
        if n >= target:
            continue
        idx = rng.choice(np.flatnonzero((y == label).to_numpy()), size=target - n, replace=True)
        extra = X.iloc[idx].to_numpy(dtype=float)
        extra = extra + rng.normal(0.0, 1.0, extra.shape) * sigma * noise
        parts_x.append(pd.DataFrame(extra, columns=X.columns))
        parts_y.append(pd.Series([label] * len(idx), name=y.name))

    return (
        pd.concat(parts_x, ignore_index=True),
        pd.concat(parts_y, ignore_index=True),
    )

def _drop_corrupted(df, kind: str):
    """
    Tira do treino as amostras fisicamente impossiveis (NaN, mao colapsada,
    sequencia congelada...) — mesma regua da validacao na coleta. Protege o
    modelo do que foi gravado antes da validacao existir.

    `bad_size` fica de fora de proposito: tamanho incomum pode ser um formato
    legado valido, e misturas de formato ja' tem tratamento proprio abaixo.
    """
    from src.validation import sample_validator as sv

    def corrupted(features) -> bool:
        return any(i.severity == "error" and i.code != "bad_size"
                   for i in sv.check_integrity(features, kind))

    mask = df["features"].map(corrupted)
    if mask.any():
        logger.warning("[Train] %d amostra(s) corrompida(s) fora do treino %s: %s "
                       "(rode scripts/audit_dataset.py para detalhes)",
                       int(mask.sum()), kind, df.loc[mask, "label"].value_counts().to_dict())
        df = df.loc[~mask].reset_index(drop=True)
    return df


def _storage_safe(name: str) -> str:
    """Remove acentos/caracteres invalidos para uso como chave no Supabase Storage."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", ascii_name).strip("_") or "MODEL"


class TrainingService:
    def __init__(self):
        os.makedirs(_MODEL_TMP_DIR, exist_ok=True)
        self.active_jobs = {}

    def _update_job(self, job_id: str, updates: dict):
        try:
            supabase.table("training_jobs").update(updates).eq("id", job_id).execute()
        except Exception as e:
            logger.warning(f"Falha ao atualizar job {job_id} (colunas faltantes?). Fallback: {e}")
            basic_updates = {k: v for k, v in updates.items() if k in ["status", "accuracy", "report", "error", "completed_at"]}
            if basic_updates:
                try:
                    supabase.table("training_jobs").update(basic_updates).eq("id", job_id).execute()
                except Exception as e2:
                    logger.error(f"Falha no fallback de update do job {job_id}: {e2}")

    def fail_orphaned_jobs(self) -> int:
        """
        Marca como falhos os jobs que ficaram "running" de uma execucao anterior.

        O treino roda numa thread do proprio processo. Se o processo morre no
        meio (hibernacao do Render, deploy, falta de memoria), o job nunca e'
        concluido e fica "running" para sempre: o app mostra progresso parado e
        nao ha' como saber que o treino foi perdido. Ao subir, qualquer job
        ainda "running" so' pode ser orfao — este processo acabou de nascer.
        """
        try:
            res = supabase.table("training_jobs").update({
                "status": "failed",
                "error": ("Treino interrompido: o servidor reiniciou durante o "
                          "treinamento (hibernacao, deploy ou falta de memoria). "
                          "Inicie o treino novamente."),
                "completed_at": "now()",
            }).eq("status", "running").execute()
            n = len(res.data or [])
            if n:
                logger.warning("[Train] %d job(s) orfao(s) marcados como falhos na inicializacao", n)
            return n
        except Exception as e:
            logger.warning("[Train] Nao foi possivel limpar jobs orfaos: %s", e)
            return 0

    def create_job(self, model_id: str, dataset_name: str) -> str:
        res = supabase.table("training_jobs").insert({
            "model_id": model_id,
            "status": "running",
            "dataset_name": dataset_name
        }).execute()
        return res.data[0]["id"]

    def train_model(self, dataset_ids: list, model_name: str) -> dict:
        model_name = model_name.upper()

        ds_res = supabase.table("datasets").select("id, name, type").in_("id", dataset_ids).execute()
        if len(ds_res.data) == 0:
            return {"status": "failed", "error": "Nenhum dataset valido encontrado."}

        static_ids = [d["id"] for d in ds_res.data if d["type"] == "static"]
        dynamic_ids = [d["id"] for d in ds_res.data if d["type"] == "dynamic"]

        job_ids = []
        reports = []

        if static_ids:
            res = self._train_static_submodel(static_ids, model_name)
            job_ids.append(res.get("job_id"))
            reports.append(res)
        
        if dynamic_ids:
            res = self._train_dynamic_submodel(dynamic_ids, model_name)
            job_ids.append(res.get("job_id"))
            reports.append(res)
            
        return {"status": "completed", "jobs": job_ids, "details": reports}

    # ================================================================
    # ESTATICO — MLPClassifier otimizado
    # ================================================================
    def _train_static_submodel(self, dataset_ids: list, model_name: str) -> dict:
        model_type = "static"
        dataset_name_grouped = f"{len(dataset_ids)} Datasets"
        
        mod_res = supabase.table("models").select("id").eq("name", model_name).eq("type", model_type).execute()
        
        if len(mod_res.data) > 0:
            model_id = mod_res.data[0]["id"]
        else:
            mod_ins = supabase.table("models").insert({
                "name": model_name,
                "type": model_type,
                "dataset_id": dataset_ids[0],
                "total_samples_trained": 0
            }).execute()
            model_id = mod_ins.data[0]["id"]

        job_id = self.create_job(model_id, dataset_name_grouped)
        
        try:
            # ── Etapa 1: Carregando dados ──────────────────────────────
            self._update_job(job_id, {"progress": 10, "current_epoch": 0, "total_epochs": 0, "stage": "loading_data"})

            data = fetch_all(
                lambda: supabase.table("samples")
                .select("label, features, user_id, created_at")
                .in_("dataset_id", dataset_ids)
            )
            
            if len(data) < 2:
                raise ValueError(f"Amostras insuficientes para treinar modelo {model_type} (minimo 2).")

            df = _drop_corrupted(pd.DataFrame(data), "static")
            if len(df) < 2:
                raise ValueError("Amostras validas insuficientes apos descartar as corrompidas.")
            data = df.to_dict("records")

            # Amostras hands_v1 (42) e holistic_v1 convivendo no mesmo treino
            # virariam NaN no DataFrame e o erro só apareceria no fit, sem
            # explicar a causa. Falhar aqui deixa a mistura evidente.
            tamanhos = {len(f) for f in df['features']}
            if len(tamanhos) > 1:
                raise ValueError(
                    "Datasets com formatos de features incompatíveis: "
                    f"{sorted(tamanhos)} features por amostra. Treine separadamente "
                    "os datasets 'só mãos' e os holísticos."
                )

            total_samples = len(df)
            holistic_dim = hf.frame_size(hf.SCHEMA_HOLISTIC_V1)
            hands_dim = hf.frame_size(hf.SCHEMA_HANDS_V1)

            if tamanhos in ({holistic_dim}, {hands_dim}):
                # Dataset holistico ou so-maos (hands_v1, 130): a letra e'
                # decidida pela FORMA DA MAO. Corpo, rosto e posicao na tela
                # ficam de fora — com eles o modelo decorava quem gravou (99%
                # no teste, 0% no B de outra pessoa). A mao 1 ocupa as mesmas
                # posicoes nos dois formatos. Ver src/training/static_trainer.py.
                self._update_job(job_id, {"progress": 30, "stage": "preparing_model"})
                t_fit = time.time()
                with threadpool_limits(limits=2):
                    result = train_hand_shape_classifier(data)
                logger.info("[Static] treino por forma da mao em %.1fs (%d amostras)",
                            time.time() - t_fit, result["used_samples"])
                clf, acc, report = result["model"], result["accuracy"], result["report"]
                evaluated = result["evaluated"]
                eval_true, eval_pred = result.get("y_true", []), result.get("y_pred", [])
                n_features, layers = hs.FEATURES, (128, 64)
                feature_schema = hs.SCHEMA_HAND_SHAPE_V1
                self._update_job(job_id, {"progress": 80, "stage": "evaluating"})
            else:
                (clf, acc, report, evaluated, n_features, layers,
                 eval_true, eval_pred) = self._fit_legacy_static(df, job_id)
                feature_schema = hf.SCHEMA_HANDS_V1

            os.makedirs(_MODEL_TMP_DIR, exist_ok=True)
            local_path = os.path.join(_MODEL_TMP_DIR, f"{model_name}_{model_type}.joblib")
            joblib.dump(clf, local_path)

            storage_path = f"{model_type}/{_storage_safe(model_name)}_group.joblib"
            with open(local_path, "rb") as f:
                try:
                    supabase.storage.from_("models").remove([storage_path])
                except:
                    pass

                supabase.storage.from_("models").upload(
                    path=storage_path,
                    file=f,
                    file_options={"content-type": "application/octet-stream"}
                )
            upload_metrics(supabase.storage, storage_path,
                           build_metrics(eval_true, eval_pred, evaluated), logger)

            model_update = {
                "storage_path": storage_path,
                "accuracy": acc,
                "classification_report": report,
                "total_samples_trained": total_samples,
                "updated_at": "now()"
            }
            try:
                supabase.table("models").update(
                    {**model_update, "feature_schema": feature_schema}
                ).eq("id", model_id).execute()
            except Exception as exc:  # coluna feature_schema pode nao existir
                logger.warning("[Static] update com feature_schema falhou (%s); gravando sem.", exc)
                supabase.table("models").update(model_update).eq("id", model_id).execute()

            self._update_job(job_id, {
                "status": "completed",
                "accuracy": acc,
                "report": report,
                "completed_at": "now()"
            })

            logger.info(
                "[Static] Modelo treinado: %s | Acc(%s): %s | Samples: %d | "
                "Features: %d (%s) | Layers: %s",
                model_name,
                "teste" if evaluated else "sem teste",
                "n/d" if acc is None else f"{acc * 100:.2f}%",
                total_samples, n_features, feature_schema, layers,
            )

            return {"status": "completed", "accuracy": acc, "job_id": job_id, "type": model_type}
            
        except Exception as e:
            logger.error(f"Erro no treinamento de {model_type}: {e}")
            self._update_job(job_id, {"status": "failed", "error": str(e), "completed_at": "now()"})
            return {"status": "failed", "error": str(e), "job_id": job_id, "type": model_type}

    def _fit_legacy_static(self, df, job_id: str):
        """
        Treino estatico antigo: MLP direto sobre as features gravadas.

        Continua valendo para datasets "so' maos" (42 features por amostra).
        Devolve (modelo, acuracia, relatorio, avaliado_em_teste, n_features, camadas).
        """
        X = pd.DataFrame(df['features'].to_list())
        y = df['label']

        total_samples = len(df)
        n_classes = y.nunique()

        # ── Etapa 2: Preparando modelo ─────────────────────────────
        self._update_job(job_id, {"progress": 30, "stage": "preparing_model"})

        # ── Holdout estratificado ──────────────────────────────────
        # A acuracia era medida com clf.predict(X) sobre os MESMOS dados do
        # fit. Com 299 features (holistic_v1) e poucas amostras a MLP decora
        # o conjunto: o app exibia ~99% enquanto o reconhecimento real
        # falhava — nao havia como distinguir modelo bom de modelo decorado.
        #
        # Estratificar exige >= 2 amostras por classe; com menos que isso
        # (ou com poucas amostras no total) nao ha' holdout possivel e o
        # treino usa tudo, sinalizando que a metrica e' otimista.
        counts = y.value_counts()
        can_split = bool(len(counts) >= 2 and counts.min() >= 2 and total_samples >= 10)

        if can_split:
            # test_size ajustado para garantir >= 1 amostra por classe no
            # teste; com muitas classes e poucas amostras, 20% nao basta.
            test_size = max(0.2, n_classes / total_samples)
            # Deixa pelo menos metade dos dados para treino.
            test_size = min(test_size, 0.4)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=test_size,
                random_state=42,
                stratify=y,
            )
        else:
            X_train, y_train = X, y
            X_test, y_test = None, None

        # ── MLP Otimizado ──────────────────────────────────────────
        # Camadas proporcionais ao numero de features e classes
        n_features = X.shape[1]
        layer1 = min(256, max(128, n_features))
        layer2 = max(64, layer1 // 2)
        layer3 = max(32, n_classes * 4)

        n_train = len(X_train)

        # early_stopping reserva validation_fraction do treino para decidir
        # a parada. Com poucas amostras essa fatia vira 3 ou 4 exemplos e a
        # decisao passa a ser ruido — pior que simplesmente treinar ate' o
        # fim com a regularizacao L2 segurando o overfitting.
        use_early_stopping = n_train >= 50

        # Os rotulos sao texto ("A", "CASA"). Com early_stopping ligado, o
        # MLPClassifier do sklearn 1.8 quebra ao pontuar a fatia interna de
        # validacao com rotulos nao numericos:
        #   TypeError: ufunc 'isnan' not supported for the input types
        # Como early_stopping era incondicional antes, TODO treino com >= 50
        # amostras falhava. Codificar para inteiro resolve na raiz; o
        # LabelEncoder viaja no joblib para reconstruir as letras depois.
        # Balanceia SO o treino (o holdout continua com a distribuicao real).
        # O MLP do sklearn nao tem class_weight: com C=344 e D=6 amostras o
        # modelo aprendia a "chutar" a letra mais frequente.
        X_train, y_train = _oversample_minorities(X_train, y_train)

        label_encoder = LabelEncoder()
        y_train_enc = label_encoder.fit_transform(y_train)

        # StandardScaler + MLP no MESMO Pipeline: o scaler e' ajustado so'
        # com os dados de treino a cada fit e viaja junto no joblib, entao a
        # inferencia aplica exatamente a mesma transformacao.
        #
        # Sem ele o holistic_v1 era treinado com blocos em escalas
        # incompativeis — maos relativas ao pulso (~+-0.1), pose relativa
        # aos ombros (~+-0.3) e rosto relativo ao centroide (~+-0.03).
        # A MLP e' sensivel a escala e o L2 (alpha) penaliza os pesos por
        # igual, entao as 117 features de rosto quase nao contribuiam:
        # somavam dimensionalidade sem informacao util, o que com poucas
        # amostras PIORA o resultado em vez de melhorar.
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(layer1, layer2, layer3),
                activation='relu',
                solver='adam',
                max_iter=800,
                random_state=42,
                early_stopping=use_early_stopping,
                validation_fraction=0.15,        # 15% para validacao
                n_iter_no_change=25,             # Paciencia
                alpha=0.001,                     # Regularizacao L2
                learning_rate='adaptive',        # Reduz LR quando estagna
                learning_rate_init=0.001,
                batch_size=min(128, max(16, len(X_train) // 4)),
            )),
        ])
        # Matrizes pequenas (lote de ~100 x 269) nao compensam o custo de
        # sincronizar dezenas de threads do BLAS: o MLP chegava a rodar ~7x
        # mais lento so' por isso, e pior onde o container enxerga mais
        # nucleos do que a cota de CPU que realmente recebe (caso do Render).
        # Limitar a 2 threads deixou o fit de ~16s em ~1,5s, com a mesma
        # acuracia, num teste local.
        t_fit = time.time()
        with threadpool_limits(limits=2):
            clf.fit(X_train, y_train_enc)
        logger.info("[Static] fit em %.1fs (%d iteracoes, %d amostras)",
                    time.time() - t_fit, clf.named_steps["mlp"].n_iter_, len(X_train))

        # Devolve os rotulos originais ao modelo.
        #
        # Reescrever `classes_` sozinho NAO basta (medido): o MLPClassifier
        # decodifica a saida de `predict` pelo seu `_label_binarizer`, que
        # continuaria devolvendo inteiros — `predict` retornava 0 em vez de
        # "A". Reajustar o binarizer nas letras alinha os dois caminhos que
        # os consumidores usam: `predict` e o par
        # `classes_[argmax(predict_proba)]` do MLDetector.
        mlp = clf.named_steps["mlp"]
        mlp._label_binarizer.fit(label_encoder.classes_)
        mlp.classes_ = label_encoder.classes_

        # ── Etapa 3: Avaliando ─────────────────────────────────────
        self._update_job(job_id, {"progress": 80, "stage": "evaluating"})

        if X_test is not None:
            # Metrica REAL: dados que o modelo nunca viu.
            y_pred = clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, zero_division=0)
            report = (
                f"Avaliado em {len(y_test)} amostras de teste "
                f"(holdout estratificado; treino: {n_train}).\n\n" + report
            )
        else:
            # Sem dados suficientes para separar teste. A acuracia aqui e'
            # de TREINO e mede memorizacao, nao generalizacao — dizer isso
            # no relatorio evita que 100% seja lido como modelo pronto.
            y_pred = clf.predict(X_train)
            acc = accuracy_score(y_train, y_pred)
            report = classification_report(y_train, y_pred, zero_division=0)
            motivo = (
                "menos de 2 amostras em alguma classe"
                if len(counts) >= 2 and counts.min() < 2
                else f"apenas {total_samples} amostras no total"
            )
            report = (
                f"ATENCAO: acuracia medida sobre os proprios dados de treino "
                f"({motivo}); ela mede memorizacao, nao acerto real. "
                f"Colete mais amostras para obter uma medida confiavel.\n\n" + report
            )

        eval_true = list(y_test) if X_test is not None else list(y_train)
        return (clf, acc, report, X_test is not None, n_features, (layer1, layer2, layer3),
                eval_true, list(y_pred))

    # ================================================================
    # DINAMICO — PyTorch GRU (LSTM-like)
    # ================================================================
    def _train_dynamic_submodel(self, dataset_ids: list, model_name: str) -> dict:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        from src.detectors.ml_detectors.lstm_model import GestureLSTM

        model_type = "dynamic"
        dataset_name_grouped = f"{len(dataset_ids)} Datasets"
        
        mod_res = supabase.table("models").select("id").eq("name", model_name).eq("type", model_type).execute()
        
        if len(mod_res.data) > 0:
            model_id = mod_res.data[0]["id"]
        else:
            mod_ins = supabase.table("models").insert({
                "name": model_name,
                "type": model_type,
                "dataset_id": dataset_ids[0],
                "total_samples_trained": 0
            }).execute()
            model_id = mod_ins.data[0]["id"]

        job_id = self.create_job(model_id, dataset_name_grouped)
        
        try:
            # Cada amostra dinamica tem window x frame (15 x 269 ~ 4 mil
            # floats): uma pagina de 1000 linhas estourava o statement timeout
            # do Supabase (57014) com 728 amostras. Paginas pequenas.
            data = fetch_all(
                lambda: supabase.table("samples").select("label, features").in_("dataset_id", dataset_ids),
                page_size=100,
            )
            
            if len(data) < 2:
                raise ValueError(f"Amostras insuficientes para treinar modelo {model_type} (minimo 2).")

            df = _drop_corrupted(pd.DataFrame(data), "dynamic")
            if len(df) < 2:
                raise ValueError("Amostras validas insuficientes apos descartar as corrompidas.")

            # ── Descarta amostras de tamanho diferente ──────────────
            # Um dataset pode misturar coletas em "so maos" (15 x 130) e
            # holistico (15 x 269) — o app deixa trocar de modo entre uma
            # gravacao e outra. np.array() falha em lista de tamanhos
            # diferentes, entao ficamos com o tamanho mais comum e avisamos
            # quais labels perderam amostras.
            lengths = df['features'].map(len)
            main_len = int(lengths.mode().iloc[0])
            mismatch = lengths != main_len
            if mismatch.any():
                dropped = df.loc[mismatch, 'label'].value_counts().to_dict()
                logger.warning(
                    "[Dynamic] %d amostra(s) descartada(s) por ter tamanho diferente de %d "
                    "(coletadas em outro modo?): %s",
                    int(mismatch.sum()), main_len, dropped,
                )
                df = df.loc[~mismatch].reset_index(drop=True)

            # ── Prepara labels ──────────────────────────────────────
            labels_unique = sorted(df['label'].unique().tolist())
            label_to_idx = {lbl: i for i, lbl in enumerate(labels_unique)}
            y_indices = df['label'].map(label_to_idx).values

            # ── Prepara features como sequencias 3D ─────────────────
            # Cada sample e um vetor flatten de (window_size * features_per_frame)
            features_list = df['features'].to_list()
            total_features = len(features_list[0])

            # Detecta features_per_frame e window_size.
            # Formatos historicos:
            # 130/65 = atual hands_v1, com pulso absoluto + xyz relativo;
            # 126/63 = xyz relativo antigo; 84/42 = xy antigo.
            # holistic_v1 = 130 (maos) + pose + face.
            holistic_size = hf.frame_size(hf.SCHEMA_HOLISTIC_V1)
            # holistic_size primeiro (e o maior) para nao casar com submultiplos.
            supported_frame_sizes = (holistic_size, 130, 126, 65, 63, 84, 42)
            features_per_frame = None
            window_size = None

            for frame_size in supported_frame_sizes:
                candidate_window = total_features // frame_size
                if candidate_window > 0 and candidate_window * frame_size == total_features:
                    features_per_frame = frame_size
                    window_size = candidate_window
                    break

            if features_per_frame is None:
                raise ValueError(
                    f"Formato de features invalido: {total_features} total. "
                    f"Esperado multiplo de um destes tamanhos por frame: {supported_frame_sizes}."
                )

            # Schema de features deste modelo (casa inferência ↔ vetor montado)
            if features_per_frame == holistic_size:
                feature_schema = hf.SCHEMA_HOLISTIC_V1
            elif features_per_frame == 130:
                feature_schema = hf.SCHEMA_HANDS_V1
            else:
                feature_schema = None  # formato legado sem schema nomeado

            if features_per_frame not in (130, holistic_size):
                logger.warning("[Dynamic] Dataset no formato legado (%d features/frame). "
                               "Recomendado regravar com formato novo.", features_per_frame)

            logger.info("[Dynamic] Dados: %d amostras, %d classes, %d frames x %d features",
                        len(df), len(labels_unique), window_size, features_per_frame)

            # Reshape para 3D: (n_samples, window_size, features_per_frame)
            X_3d = np.array(features_list, dtype=np.float32).reshape(-1, window_size, features_per_frame)
            y_arr = np.array(y_indices, dtype=np.int64)

            # ── Holdout estratificado ───────────────────────────────
            # Serve a dois propositos: medir acerto real (antes a acuracia era
            # calculada sobre os proprios dados de treino) e parar o treino
            # quando a validacao para de melhorar. Parar pela loss de TREINO
            # nunca dispara na pratica — ela segue caindo devagar — e o treino
            # rodava as 300 epocas sempre.
            counts = np.bincount(y_arr, minlength=len(labels_unique))
            can_split = bool(len(labels_unique) >= 2 and counts.min() >= 2 and len(y_arr) >= 20)
            if can_split:
                test_size = min(0.4, max(0.2, len(labels_unique) / len(y_arr)))
                idx_train, idx_val = train_test_split(
                    np.arange(len(y_arr)), test_size=test_size,
                    random_state=42, stratify=y_arr,
                )
            else:
                idx_train, idx_val = np.arange(len(y_arr)), None

            # ── Modelo GRU ──────────────────────────────────────────
            # hidden_size 64 (era 128): o custo da GRU cresce com o quadrado do
            # tamanho oculto e, com poucas amostras por gesto, 128 so' aumentava
            # o tempo e o overfitting. O valor vai no checkpoint, entao a
            # inferencia reconstroi o modelo com o mesmo tamanho.
            num_classes = len(labels_unique)
            hidden_size = 64
            num_layers = 2
            dropout = 0.3
            bidirectional = True

            model = GestureLSTM(
                input_size=features_per_frame,
                hidden_size=hidden_size,
                num_layers=num_layers,
                num_classes=num_classes,
                dropout=dropout,
                bidirectional=bidirectional,
                pooling="mean",
            )

            # ── Treinamento ─────────────────────────────────────────
            X_tensor = torch.from_numpy(X_3d)
            y_tensor = torch.from_numpy(y_arr)

            X_tr, y_tr = X_tensor[idx_train], y_tensor[idx_train]
            n_train = len(idx_train)
            dataset_torch = TensorDataset(X_tr, y_tr)
            # Lote maior = menos passos por epoca (cada passo tem custo fixo
            # alto numa GRU em CPU). drop_last evita um lote final de 1 amostra,
            # que quebra o BatchNorm em modo treino.
            batch_size = min(64, max(8, n_train // 8))
            loader = DataLoader(
                dataset_torch, batch_size=batch_size, shuffle=True,
                drop_last=(n_train % batch_size == 1),
            )

            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=6
            )

            def _val_loss():
                model.eval()
                with torch.no_grad():
                    return criterion(model(X_tensor[idx_val]), y_tensor[idx_val]).item()

            # Training loop
            num_epochs = 150
            best_loss = float('inf')
            patience = 15
            patience_counter = 0
            best_state = None
            t_start = time.time()

            # Reporta inicio do treinamento
            self._update_job(job_id, {
                "progress": 0, "current_epoch": 0, "total_epochs": num_epochs,
                "stage": "training"
            })

            for epoch in range(num_epochs):
                model.train()
                total_loss = 0.0
                correct = 0
                total = 0

                for batch_X, batch_y in loader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                    total_loss += loss.item() * batch_X.size(0)
                    _, predicted = outputs.max(1)
                    correct += predicted.eq(batch_y).sum().item()
                    total += batch_y.size(0)

                avg_loss = total_loss / total
                acc_epoch = correct / total
                monitored = _val_loss() if idx_val is not None else avg_loss
                scheduler.step(monitored)

                # Early stopping
                if monitored < best_loss - 1e-4:
                    best_loss = monitored
                    patience_counter = 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info("[Dynamic] Early stopping na epoch %d (loss: %.4f)", epoch, best_loss)
                        # Reporta 100% no early stopping
                        self._update_job(job_id, {
                            "progress": 100, "current_epoch": epoch + 1,
                            "total_epochs": num_epochs, "stage": "evaluating"
                        })
                        break

                # Reporta progresso a cada 5 epochs (evita spam no banco)
                if (epoch + 1) % 5 == 0 or epoch == 0:
                    progress_pct = int((epoch + 1) / num_epochs * 100)
                    self._update_job(job_id, {
                        "progress": progress_pct,
                        "current_epoch": epoch + 1,
                        "total_epochs": num_epochs,
                        "stage": "training"
                    })

                if (epoch + 1) % 10 == 0:
                    logger.info("[Dynamic] Epoch %d/%d - Loss: %.4f - Acc: %.2f%% - %.0fs",
                                epoch + 1, num_epochs, avg_loss, acc_epoch * 100,
                                time.time() - t_start)

            # Restaura melhor estado
            if best_state:
                model.load_state_dict(best_state)
            logger.info("[Dynamic] Treino concluido em %.0fs (%d amostras de treino)",
                        time.time() - t_start, n_train)

            # ── Avaliacao final ─────────────────────────────────────
            model.eval()
            eval_idx = idx_val if idx_val is not None else idx_train
            with torch.no_grad():
                _, all_preds = model(X_tensor[eval_idx]).max(1)
                all_preds_np = all_preds.numpy()

            y_true_labels = [labels_unique[i] for i in y_arr[eval_idx]]
            y_pred_labels = [labels_unique[i] for i in all_preds_np]

            acc = accuracy_score(y_true_labels, y_pred_labels)
            report = classification_report(y_true_labels, y_pred_labels, zero_division=0)
            if idx_val is not None:
                report = (
                    f"Avaliado em {len(eval_idx)} amostras de teste "
                    f"(holdout estratificado; treino: {n_train}).\n\n" + report
                )
            else:
                report = (
                    "ATENCAO: poucas amostras para separar teste; a acuracia foi medida "
                    "nos proprios dados de treino e mede memorizacao, nao acerto real.\n\n"
                    + report
                )

            # ── Salva modelo ────────────────────────────────────────
            os.makedirs(_MODEL_TMP_DIR, exist_ok=True)
            local_path = os.path.join(_MODEL_TMP_DIR, f"{model_name}_{model_type}.pt")

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "classes": labels_unique,
                "input_size": features_per_frame,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "bidirectional": bidirectional,
                "pooling": "mean",
                "window_size": window_size,
                "feature_schema": feature_schema,
            }
            torch.save(checkpoint, local_path)

            # Upload para Supabase Storage (.pt em vez de .joblib)
            storage_path = f"{model_type}/{_storage_safe(model_name)}_group.pt"
            with open(local_path, "rb") as f:
                try:
                    supabase.storage.from_("models").remove([storage_path])
                except:
                    pass
                # Remove eventual .joblib antigo tambem
                try:
                    supabase.storage.from_("models").remove([f"{model_type}/{_storage_safe(model_name)}_group.joblib"])
                except:
                    pass

                supabase.storage.from_("models").upload(
                    path=storage_path,
                    file=f,
                    file_options={"content-type": "application/octet-stream"}
                )
            upload_metrics(supabase.storage, storage_path,
                           build_metrics(y_true_labels, y_pred_labels, idx_val is not None), logger)

            model_update = {
                "storage_path": storage_path,
                "accuracy": acc,
                "classification_report": report,
                "total_samples_trained": len(df),
                "updated_at": "now()"
            }
            if feature_schema:
                model_update["feature_schema"] = feature_schema
            try:
                supabase.table("models").update(model_update).eq("id", model_id).execute()
            except Exception as col_err:
                # Coluna feature_schema pode não existir ainda (migração pendente)
                logger.warning("[Dynamic] update de modelo sem feature_schema (migração pendente?): %s", col_err)
                model_update.pop("feature_schema", None)
                supabase.table("models").update(model_update).eq("id", model_id).execute()

            self._update_job(job_id, {
                "status": "completed",
                "accuracy": acc,
                "report": report,
                "completed_at": "now()"
            })

            logger.info("[Dynamic] GRU treinado: %s | Acc: %.2f%% | Samples: %d | Classes: %s",
                        model_name, acc * 100, len(df), labels_unique)

            return {"status": "completed", "accuracy": acc, "job_id": job_id, "type": model_type}
            
        except Exception as e:
            logger.error(f"Erro no treinamento de {model_type}: {e}", exc_info=True)
            self._update_job(job_id, {"status": "failed", "error": str(e), "completed_at": "now()"})
            return {"status": "failed", "error": str(e), "job_id": job_id, "type": model_type}

    def get_job_status(self, job_id: str) -> dict:
        res = supabase.table("training_jobs").select("*").eq("id", job_id).execute()
        if len(res.data) == 0:
            return {"error": "Job not found"}
        return res.data[0]

    def list_models(self) -> dict:
        res = supabase.table("models").select("*").execute()
        grouped = {}
        for m in res.data:
            name = m["name"]
            if name not in grouped:
                grouped[name] = {
                    "id": name, 
                    "name": name,
                    "static_model": None,
                    "dynamic_model": None,
                    "total_samples": 0
                }
            if m["type"] == "static":
                grouped[name]["static_model"] = m
            else:
                grouped[name]["dynamic_model"] = m
            
            grouped[name]["total_samples"] += m.get("total_samples_trained", 0)

        return {"models": list(grouped.values())}

    def get_model_metrics(self, model_name: str) -> dict:
        """
        Metricas de cada parte (static/dynamic) de um modelo: a matriz de
        confusao gravada no treino, ou None para modelos treinados antes dela
        existir (o relatorio em texto segue disponivel).
        """
        import json
        from src.training.metrics import metrics_storage_path

        rows = (supabase.table("models")
                .select("id, name, type, storage_path, accuracy, classification_report, "
                        "total_samples_trained, updated_at")
                .eq("name", model_name.upper()).execute().data)
        if not rows:
            return {"ok": False, "error": "Modelo não encontrado."}

        out = {"ok": True, "name": model_name.upper(), "parts": {}}
        for m in rows:
            metrics = None
            if m.get("storage_path"):
                try:
                    raw = supabase.storage.from_("models").download(metrics_storage_path(m["storage_path"]))
                    metrics = json.loads(raw)
                except Exception:
                    metrics = None  # treinado antes das metricas estruturadas
            out["parts"][m["type"]] = {
                "accuracy": m.get("accuracy"),
                "report": m.get("classification_report"),
                "total_samples_trained": m.get("total_samples_trained"),
                "updated_at": m.get("updated_at"),
                "metrics": metrics,
            }
        return out

    def activate_model(self, model_id_or_name: str) -> dict:
        import yaml
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "config.yaml")
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        static_dir = config["ml"]["model_path"]
        dynamic_dir = config["dynamic_ml"]["model_path"]

        os.makedirs(static_dir, exist_ok=True)
        os.makedirs(dynamic_dir, exist_ok=True)

        try:
            # Tenta buscar por Nome (seguro contra caracteres especiais)
            mod_res = supabase.table("models").select("*").eq("name", model_id_or_name.upper()).execute()
            if not mod_res.data:
                # Tenta buscar por ID
                mod_res = supabase.table("models").select("*").eq("id", model_id_or_name).execute()

            if not mod_res.data:
                logger.error("[TrainingService] Modelo '%s' nao encontrado no banco de dados", model_id_or_name)
                return {"error": "Model not found"}

            actual_model_name = mod_res.data[0]["name"].upper()
            for model in mod_res.data:
                storage_path = model.get("storage_path")
                if not storage_path:
                    continue

                if model["type"] == "static":
                    target_path = os.path.join(static_dir, f"{actual_model_name}.joblib")
                else:
                    # Dinamico: extensao depende do formato (.pt para LSTM, .joblib para MLP antigo)
                    ext = ".pt" if storage_path.endswith(".pt") else ".joblib"
                    target_path = os.path.join(dynamic_dir, f"{actual_model_name}{ext}")
                    # Remove formato antigo se existir
                    old_ext = ".joblib" if ext == ".pt" else ".pt"
                    old_path = os.path.join(dynamic_dir, f"{actual_model_name}{old_ext}")
                    if os.path.exists(old_path):
                        os.remove(old_path)

                data = supabase.storage.from_("models").download(storage_path)
                with open(target_path, 'wb') as f:
                    f.write(data)

                logger.info("[TrainingService] Modelo '%s' (%s) salvo em: %s", actual_model_name, model["type"], target_path)

            return {"ok": True, "active_model": actual_model_name, "type": "hybrid"}
        except Exception as e:
            logger.error("[TrainingService] Falha ao ativar modelo '%s': %s", model_id_or_name, e)
            return {"ok": False, "error": str(e)}

    def report_fatal_error(self, model_name: str, error_msg: str, dataset_ids: list):
        model_name = model_name.upper()
        dataset_id = dataset_ids[0] if dataset_ids else None
        
        mod_res = supabase.table("models").select("id").eq("name", model_name).execute()
        if len(mod_res.data) > 0:
            model_id = mod_res.data[0]["id"]
        else:
            try:
                mod_ins = supabase.table("models").insert({
                    "name": model_name,
                    "type": "unknown",
                    "dataset_id": dataset_id,
                    "total_samples_trained": 0
                }).execute()
                model_id = mod_ins.data[0]["id"]
            except Exception as e:
                logger.error(f"Failed to create dummy model for fatal error: {e}")
                return
                
        try:
            supabase.table("training_jobs").insert({
                "model_id": model_id,
                "status": "failed",
                "error": error_msg,
                "dataset_name": "Error",
                "completed_at": "now()"
            }).execute()
        except Exception as e:
            logger.error(f"Failed to create fatal error job: {e}")
