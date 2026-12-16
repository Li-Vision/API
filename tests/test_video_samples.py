"""Conversao de video para amostras: espelho, proporcao, maos, janelas e rota."""
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# supabase_client valida env e resolve DNS no import; o stub evita rede no teste.
_fake = types.ModuleType("src.core.supabase_client")
_fake.supabase = None
_fake.supabase_admin = None
_fake.supabase_auth = None
sys.modules.setdefault("src.core.supabase_client", _fake)

from src.data_collection import video_samples as vs  # noqa: E402


def _hand(x=0.5, y=0.5):
    return [[x + i * 0.005, y - i * 0.004, 0.01] for i in range(21)]


def _pose():
    return [[0.5, 0.5, 0.0, 0.9] for _ in range(33)]


def _opts(**kw):
    base = dict(kind="static", width=480, height=640)
    base.update(kw)
    return vs.VideoOptions(**base)


def _clip(n, fps=30.0, moving=True, hands=None):
    return [vs.RawFrame(t=i / fps, pose=_pose(),
                        hands=hands or [_hand(0.3 + (0.008 * i if moving else 0))])
            for i in range(n)]


def test_pontos_sao_espelhados_como_no_app():
    pose = _pose()
    pose[11][0], pose[12][0] = 0.7, 0.3  # pessoa de frente, imagem crua
    raw = vs.RawFrame(t=0, hands=[_hand(0.2)], pose=pose)
    frame = vs.to_app_frame(raw, _opts())
    assert frame.hands[0][0].x == pytest.approx(0.8)
    # Nas amostras do app o ombro 11 fica a' esquerda do 12.
    assert frame.pose[11].x < frame.pose[12].x


@pytest.mark.parametrize("width,height", [(576, 1038), (1920, 1080)])
def test_proporcao_do_app_preserva_a_forma_em_pixels(width, height):
    raw = vs.RawFrame(t=0, hands=[_hand()], pose=_pose())
    hand = vs.to_app_frame(raw, _opts(width=width, height=height)).hands[0]
    dx_video = (raw.hands[0][10][0] - raw.hands[0][0][0]) * width
    dx_app = (hand[10].x - hand[0].x) * height * vs.APP_ASPECT
    assert dx_app == pytest.approx(-dx_video)  # mesmo tamanho, espelhado
    center = vs.to_app_frame(vs.RawFrame(t=0, hands=[[[0.5, 0.5, 0]] * 21], pose=_pose()),
                             _opts(width=width, height=height))
    assert center.hands[0][0].x == pytest.approx(0.5)


def test_uma_mao_fica_com_a_mais_alta():
    raw = vs.RawFrame(t=0, hands=[_hand(0.6, 0.9), _hand(0.2, 0.4)], pose=_pose())
    assert len(vs.to_app_frame(raw, _opts()).hands) == 2
    only = vs.to_app_frame(raw, _opts(one_hand=True)).hands
    assert len(only) == 1 and only[0][0].y == pytest.approx(0.4)


def test_holistico_exige_corpo_ou_rosto():
    raw = vs.RawFrame(t=0, hands=[_hand()])
    assert vs.to_app_frame(raw, _opts()) is None
    assert vs.to_app_frame(raw, _opts(holistic=False)) is not None


def test_estatico_amostra_na_taxa_e_respeita_o_trecho():
    plan = vs.build_samples(_clip(300), _opts(start=2.0, end=4.0))
    assert 10 <= plan.stats["samples"] <= 11
    assert all(len(s) == 1 for s in plan.samples)


def test_dinamico_gera_janelas_de_15_com_movimento():
    plan = vs.build_samples(_clip(90), _opts(kind="dynamic", rates=(10,)))
    assert plan.samples and all(len(s) == vs.DYNAMIC_WINDOW for s in plan.samples)
    parado = vs.build_samples(_clip(90, moving=False), _opts(kind="dynamic", rates=(10,)))
    assert not parado.samples and parado.stats["still_windows"] > 0


def test_buraco_longo_sem_mao_separa_sequencias():
    frames = _clip(60)
    for f in frames[20:40]:  # 0,67 s sem mao
        f.hands = []
    plan = vs.build_samples(frames, _opts(kind="dynamic", rates=(30,), stride=1))
    assert len(plan.samples) == 2 * (20 - vs.DYNAMIC_WINDOW + 1)


def test_limite_de_amostras():
    plan = vs.build_samples(_clip(3000), _opts(rates=(30,)))
    assert len(plan.samples) == vs.MAX_SAMPLES


@pytest.mark.parametrize("bad", [
    [{"hands": []}],
    [{"t": 0, "hands": [[[0, 0, 0]] * 5]}],
    [{"t": 0, "hands": [[["a", 0, 0]] * 21]}],
    [{"t": 0, "hands": [[[None, 0, 0]] * 21]}],
    [{"t": 0, "pose": [[0, 0, 0]]}],
])
def test_frames_mal_formados_sao_recusados(bad):
    with pytest.raises(ValueError):
        vs.parse_raw_frames(bad)


def _client(monkeypatch, role="admin"):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api.routes import collect_routes
    from src.api.routes.auth_routes import verify_token
    from src.services import video_import

    saved = []
    monkeypatch.setattr(video_import, "dataset_conflict", lambda *a: None)
    monkeypatch.setattr(video_import, "save_plan",
                        lambda plan, *a, **k: saved.append(len(plan.samples)) or {"accepted": 1})
    app = FastAPI()
    app.include_router(collect_routes.router)
    app.dependency_overrides[verify_token] = lambda: {"role": role, "user_id": "u1"}
    return TestClient(app), saved


def _payload(**kw):
    frames = [{"t": f.t, "hands": f.hands, "pose": f.pose} for f in _clip(60)]
    return {"label": "Z", "dataset_name": "T", "kind": "static", "width": 480, "height": 640,
            "frames": frames, **kw}


def test_rota_simula_sem_gravar_e_grava_so_com_commit(monkeypatch):
    client, saved = _client(monkeypatch)
    dry = client.post("/collect/video-frames", json=_payload()).json()
    assert dry["ok"] and not dry["committed"] and dry["stats"]["samples"] > 0 and not saved
    done = client.post("/collect/video-frames", json=_payload(commit=True)).json()
    assert done["committed"] and saved == [dry["stats"]["samples"]]


def test_rota_e_so_para_admin(monkeypatch):
    client, _ = _client(monkeypatch, role="user")
    assert client.post("/collect/video-frames", json=_payload()).status_code == 403
