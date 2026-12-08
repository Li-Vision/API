from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Literal, Optional
from src.api.routes.auth_routes import verify_token

class PointModel(BaseModel):
    x: float
    y: float
    z: float

class HandModel(BaseModel):
    landmark: List[PointModel]

class StaticPayload(BaseModel):
    label: str
    dataset_name: str
    # Formato legado: {"landmark": [...21 pontos]} — só a mão.
    # Formato holístico: {"hands": [[...]], "pose": [...], "face": [...]}.
    # A forma do objeto decide o schema; ver parse_input.
    landmarks: Dict[str, Any]

class DynamicStartPayload(BaseModel):
    label: str
    dataset_name: str

router = APIRouter(prefix="/collect", tags=["Collection"])

def get_service():
    from src.api.app_state import state
    return state.collection_service

@router.post("/static")
def collect_static(payload: StaticPayload, user: dict = Depends(verify_token)):
    # `def` (nao async): o servico faz chamadas sincronas ao Supabase; o
    # FastAPI roda rotas `def` num threadpool, sem travar o event loop (e o
    # WebSocket de quem esta' coletando ao mesmo tempo).
    #
    # Resposta: {"ok": True, "queued": True, "ticket_id", "sample_count"}. A
    # validacao (semelhanca com o dataset + modelo) roda em background; o
    # veredito sai em GET /collect/tickets/{ticket_id}. Amostra corrompida
    # volta na hora com ok=False.
    from src.api.holistic import parse_input

    raw = payload.landmarks
    try:
        # Legado ({"landmark": [...]}) vira uma lista de uma mão só; o formato
        # holístico ({"hands", "pose", "face"}) passa direto para o parser.
        if "landmark" in raw:
            frame = parse_input([raw["landmark"]])
        else:
            frame = parse_input(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return get_service().collect_static(payload.label, frame, payload.dataset_name, user.get("user_id"))

def require_admin(user: dict = Depends(verify_token)):
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Permissão negada. Apenas admins podem realizar esta ação.")
    return user

class VideoFramesPayload(BaseModel):
    """Pontos extraidos de um video no navegador (o video em si nao e' enviado)."""
    label: str = Field(min_length=1, max_length=60)
    dataset_name: str = Field(min_length=1, max_length=80)
    kind: Literal["static", "dynamic"]
    width: int = Field(gt=0, le=8192)
    height: int = Field(gt=0, le=8192)
    one_hand: bool = False
    holistic: bool = True
    start: float = Field(0.0, ge=0)
    end: Optional[float] = Field(None, ge=0)
    # False = so' simula: devolve quantas amostras sairiam, sem gravar.
    commit: bool = False
    # Pontos detectados na imagem NAO espelhada (o navegador desfaz o espelho).
    # {"t": s, "hands": [[[x,y,z]×21]], "pose": [[x,y,z,vis]×33], "face": [[x,y,z]]}
    frames: List[Dict[str, Any]] = Field(min_length=1, max_length=900)


@router.post("/video-frames")
def collect_video_frames(payload: VideoFramesPayload, admin: dict = Depends(require_admin)):
    from src.data_collection import video_samples as vs
    from src.services.video_import import dataset_conflict, save_plan

    try:
        plan = vs.build_samples(vs.parse_raw_frames(payload.frames), vs.VideoOptions(
            kind=payload.kind, width=payload.width, height=payload.height,
            one_hand=payload.one_hand, holistic=payload.holistic,
            start=payload.start, end=payload.end,
        ))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    conflict = dataset_conflict(payload.dataset_name, payload.kind, payload.holistic)
    if conflict:
        return {"ok": False, "error": conflict}
    if not payload.commit:
        return {"ok": True, "committed": False, "stats": plan.stats}
    if not plan.samples:
        return {"ok": False, "error": "O vídeo não gerou nenhuma amostra."}
    result = save_plan(plan, payload.kind, payload.label.strip(), payload.dataset_name.strip(),
                       admin.get("user_id"))
    return {"ok": True, "committed": True, "stats": plan.stats, "result": result}


@router.post("/dynamic/start")
async def collect_dynamic_start(payload: DynamicStartPayload, user: dict = Depends(verify_token)):
    return get_service().collect_dynamic_start(payload.label, payload.dataset_name, user.get("user_id"))

@router.post("/dynamic/stop")
async def collect_dynamic_stop():
    return get_service().collect_dynamic_stop()

@router.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str, wait: float = 0.0, user: dict = Depends(verify_token)):
    """
    Veredito da validacao de uma amostra enfileirada.

    `status`: queued | processing | accepted | suspect | rejected | error.
    `wait` (s, ate' 10): segura a resposta ate' o veredito sair (long-poll).
    """
    if wait > 0:
        from src.services.collection_queue import collection_queue
        collection_queue.wait(ticket_id, timeout=min(wait, 10.0))
    return get_service().get_ticket(ticket_id)

@router.get("/datasets")
async def get_datasets(user: dict = Depends(verify_token)):
    return get_service().get_datasets()

@router.get("/datasets/{dataset_id}/stats")
async def get_dataset_stats(dataset_id: str, user: dict = Depends(verify_token)):
    return get_service().get_dataset_info(dataset_id)

@router.get("/ranking")
async def get_ranking(user: dict = Depends(verify_token)):
    return get_service().get_ranking()

class RenameDatasetPayload(BaseModel):
    new_name: str

class RenameLabelPayload(BaseModel):
    new_label: str

@router.delete("/datasets/{dataset_id}")
async def delete_dataset(dataset_id: str, force: bool = False, admin: dict = Depends(require_admin)):
    return get_service().delete_dataset(dataset_id, force=force)

@router.put("/datasets/{dataset_id}")
async def rename_dataset(dataset_id: str, payload: RenameDatasetPayload, admin: dict = Depends(require_admin)):
    return get_service().rename_dataset(dataset_id, payload.new_name)

@router.delete("/datasets/{dataset_id}/labels/{label}")
async def delete_label(dataset_id: str, label: str, admin: dict = Depends(require_admin)):
    return get_service().delete_label(dataset_id, label)

@router.put("/datasets/{dataset_id}/labels/{label}")
async def rename_label(dataset_id: str, label: str, payload: RenameLabelPayload, admin: dict = Depends(require_admin)):
    return get_service().rename_label(dataset_id, label, payload.new_label)

# ---- Quarentena: amostras suspeitas, fora do treino ate' revisao ----------

@router.get("/quarantine")
def list_quarantine(dataset_id: Optional[str] = None, label: Optional[str] = None,
                    with_features: bool = False, admin: dict = Depends(require_admin)):
    return get_service().list_quarantine(dataset_id, label, with_features)

class ApproveQuarantinePayload(BaseModel):
    # Rotulo corrigido; vazio/ausente mantem o rotulo gravado.
    label: Optional[str] = None

@router.get("/quarantine/{item_id}")
def get_quarantine_item(item_id: str, admin: dict = Depends(require_admin)):
    return get_service().get_quarantine_item(item_id)

@router.post("/quarantine/{item_id}/approve")
def approve_quarantine(item_id: str, payload: Optional[ApproveQuarantinePayload] = None,
                       admin: dict = Depends(require_admin)):
    return get_service().approve_quarantine(item_id, payload.label if payload else None)

@router.get("/audit-summary")
def audit_summary(admin: dict = Depends(require_admin)):
    """Amostras ja' gravadas que a auditoria aponta, por dataset."""
    return get_service().audit_summary()

class QuarantineSuspectsPayload(BaseModel):
    limit: int = Field(100, ge=1, le=100)

@router.post("/datasets/{dataset_id}/quarantine-suspects")
def quarantine_suspects(dataset_id: str, payload: Optional[QuarantineSuspectsPayload] = None,
                        admin: dict = Depends(require_admin)):
    """Move as piores suspeitas para a quarentena (reversivel pela aprovacao)."""
    return get_service().quarantine_suspects(dataset_id, payload.limit if payload else 100)

@router.get("/datasets/{dataset_id}/audit")
def audit_dataset(dataset_id: str, label: Optional[str] = None, status: Optional[str] = None,
                  limit: int = 60, offset: int = 0, admin: dict = Depends(require_admin)):
    """
    Explorador de datasets: veredito de cada amostra (piores primeiro),
    resumo por sinal e as features da pagina para desenhar a mao.
    `status`: accepted | suspect | rejected | problems (suspect+rejected) | all.
    Calculada em segundo plano e guardada; `state`: computing | ready.
    """
    return get_service().audit_dataset(dataset_id, label, status, limit, offset)

@router.delete("/samples/{sample_id}")
def delete_sample(sample_id: str, admin: dict = Depends(require_admin)):
    return get_service().delete_sample(sample_id)

@router.get("/datasets/{dataset_id}/labels/{label}/example")
def label_example(dataset_id: str, label: str, admin: dict = Depends(require_admin)):
    """Amostra tipica de um sinal, para comparar na revisao da quarentena."""
    return get_service().label_example(dataset_id, label)

@router.delete("/quarantine/{item_id}")
def discard_quarantine(item_id: str, admin: dict = Depends(require_admin)):
    return get_service().discard_quarantine(item_id)