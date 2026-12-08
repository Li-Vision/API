"""
Transforma os landmarks de um VIDEO nas mesmas amostras que o app grava.

Logica pura (sem MediaPipe, OpenCV ou banco). Quem detecta os pontos e' o
`video_detector` (script local) ou o navegador (painel web); as regras ficam
so' aqui, para os dois caminhos produzirem a mesma coisa.

O que muda de um video para a camera do app, e como e' corrigido:

- espelho: o app detecta na imagem CRUA da camera e depois espelha os pontos
  (x -> 1 - x). Aqui os pontos tambem tem de vir de uma imagem nao espelhada:
  quem detecta desfaz o espelho do video "de selfie" ANTES de detectar. Corrigir
  so' as coordenadas depois nao basta: o MediaPipe troca esquerda e direita do
  corpo e do rosto numa imagem espelhada;
- proporcao: o app mede os pontos numa imagem 480x640 (3:4). Os pontos do
  video sao remapeados para esse quadro, sem cortar nem esticar a imagem;
- ritmo: o aparelho entrega frames num ritmo que varia, entao as sequencias
  dinamicas sao geradas em mais de uma taxa;
- trechos: da' para limitar o intervalo e ficar so' com a mao que sinaliza.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from src.api.holistic import HolisticFrame, MockLandmark, dedupe_hands
from src.data_collection import holistic_features as hf

APP_ASPECT = 0.75           # 480 / 640
DYNAMIC_WINDOW = 15
MIN_MOTION = 0.0015         # mesmo portao de config.yaml (dynamic_ml.min_motion)
MAX_GAP_SECONDS = 0.4       # sem mao por mais que isto = outra sequencia
MAX_SAMPLES = 300           # por importacao

KIND_STATIC = "static"
KIND_DYNAMIC = "dynamic"


@dataclass
class RawFrame:
    """Pontos crus de um frame, detectados na imagem NAO espelhada."""
    t: float
    hands: list = field(default_factory=list)   # 0..2 maos x 21 x (x, y, z)
    pose: Optional[list] = None                 # 33 x (x, y, z[, visibility])
    face: Optional[list] = None                 # 468+ x (x, y, z)


@dataclass
class VideoOptions:
    kind: str                       # "static" | "dynamic"
    width: int                      # pixels do video
    height: int
    holistic: bool = True
    one_hand: bool = False          # ignora a mao parada (fica a mais alta)
    start: float = 0.0
    end: Optional[float] = None
    rates: Optional[Tuple[float, ...]] = None   # amostras por segundo
    stride: int = 5                 # passo entre janelas dinamicas

    def sample_rates(self) -> Tuple[float, ...]:
        if self.rates:
            return tuple(self.rates)
        return (5.0,) if self.kind == KIND_STATIC else (5.0, 10.0, 15.0)


@dataclass
class VideoPlan:
    """Amostras prontas: cada uma com 1 frame (estatico) ou 15 (dinamico)."""
    samples: List[List[HolisticFrame]]
    stats: dict


def _check_options(opts: VideoOptions) -> None:
    if opts.kind not in (KIND_STATIC, KIND_DYNAMIC):
        raise ValueError("Tipo deve ser 'static' ou 'dynamic'.")
    if opts.width <= 0 or opts.height <= 0:
        raise ValueError("Dimensões do vídeo inválidas.")
    if any(not 1.0 <= r <= 60.0 for r in opts.sample_rates()):
        raise ValueError("Taxa de amostragem deve ficar entre 1 e 60 por segundo.")
    if opts.stride < 1:
        raise ValueError("O passo entre janelas deve ser 1 ou mais.")


def _points(raw, minimum: int) -> Optional[list]:
    if raw is None or len(raw) < minimum:
        return None
    return raw


def to_app_frame(raw: RawFrame, opts: VideoOptions) -> Optional[HolisticFrame]:
    """
    Converte um frame do video para o referencial do app, ou None se nao serve
    (sem mao; ou, no modo holistico, sem corpo e sem rosto).
    """
    canvas_w = opts.height * APP_ASPECT
    scale = opts.width / canvas_w
    offset = (canvas_w - opts.width) / 2.0 / canvas_w

    def convert(p) -> MockLandmark:
        x = 1.0 - (float(p[0]) * scale + offset)  # mesmo espelho do app
        visibility = float(p[3]) if len(p) > 3 and p[3] is not None else None
        return MockLandmark(x, float(p[1]), float(p[2]) * scale, visibility)

    hands = [[convert(p) for p in hand[:21]] for hand in raw.hands if len(hand) >= 21]
    hands = dedupe_hands(hands)[:2]
    if not hands:
        return None
    if opts.one_hand and len(hands) > 1:
        hands = [min(hands, key=lambda h: h[0].y)]

    pose = face = None
    if opts.holistic:
        raw_pose = _points(raw.pose, 33)
        raw_face = _points(raw.face, max(hf.FACE_INDICES) + 1)
        pose = [convert(p) for p in raw_pose] if raw_pose else None
        face = [convert(p) for p in raw_face] if raw_face else None
        if pose is None and face is None:
            return None  # viraria uma amostra "so' maos" num dataset holistico

    return HolisticFrame(hands=hands, pose=pose, face=face, aspect=APP_ASPECT)


def _resample(frames: List[RawFrame], rate: float) -> List[RawFrame]:
    """Escolhe os frames mais proximos de uma grade de `rate` por segundo."""
    if not frames:
        return []
    picked, i = [], 0
    step = 1.0 / rate
    target = frames[0].t
    while target <= frames[-1].t + 1e-9:
        while i + 1 < len(frames) and abs(frames[i + 1].t - target) <= abs(frames[i].t - target):
            i += 1
        if not picked or picked[-1] is not frames[i]:
            picked.append(frames[i])
        target += step
    return picked


def _runs(frames: List[RawFrame], opts: VideoOptions, rate: float) -> List[List[HolisticFrame]]:
    """Trechos continuos com mao. Falhas curtas sao puladas, como faz o app."""
    runs, current, last_t = [], [], None
    # Entre duas amostras vizinhas ha' ~1/rate s: a falha tolerada nunca e'
    # menor que isso, senao taxas baixas quebrariam todo trecho.
    max_gap = max(MAX_GAP_SECONDS, 1.5 / rate)
    for raw in frames:
        frame = to_app_frame(raw, opts)
        if frame is None:
            continue
        if last_t is not None and raw.t - last_t > max_gap + 1e-9:
            runs.append(current)
            current = []
        current.append(frame)
        last_t = raw.t
    if current:
        runs.append(current)
    return runs


def build_samples(frames: List[RawFrame], opts: VideoOptions) -> VideoPlan:
    _check_options(opts)
    end = float("inf") if opts.end is None else opts.end
    inside = sorted((f for f in frames if opts.start <= f.t <= end), key=lambda f: f.t)

    samples: List[List[HolisticFrame]] = []
    still = 0
    for rate in opts.sample_rates():
        picked = _resample(inside, rate)
        if opts.kind == KIND_STATIC:
            samples.extend([f] for f in (to_app_frame(r, opts) for r in picked) if f)
            continue
        for run in _runs(picked, opts, rate):
            for i in range(0, len(run) - DYNAMIC_WINDOW + 1, opts.stride):
                window = run[i:i + DYNAMIC_WINDOW]
                vectors = [hf.build_frame_vector(f, hf.SCHEMA_HANDS_V1) for f in window]
                if hf.window_motion(vectors) < MIN_MOTION:
                    still += 1
                    continue
                samples.append(window)

    if len(samples) > MAX_SAMPLES:  # reduz por igual, sem descartar so' o final
        step = len(samples) / MAX_SAMPLES
        samples = [samples[int(i * step)] for i in range(MAX_SAMPLES)]

    stats = {
        "video_frames": len(frames),
        "frames_in_range": len(inside),
        "frames_usable": sum(to_app_frame(r, opts) is not None for r in inside),
        "still_windows": still,
        "samples": len(samples),
    }
    return VideoPlan(samples=samples, stats=stats)


def parse_raw_frames(items) -> List[RawFrame]:
    """Valida os frames enviados pelo navegador (listas [x, y, z[, vis]])."""
    def points(value, minimum, maximum, name):
        if value is None:
            return None
        if not isinstance(value, list) or not minimum <= len(value) <= maximum:
            raise ValueError(f"'{name}' com quantidade de pontos inválida.")
        for p in value:
            if not isinstance(p, list) or not 3 <= len(p) <= 4:
                raise ValueError(f"'{name}' tem um ponto mal formado.")
            if any(v is not None and not isinstance(v, (int, float)) for v in p):
                raise ValueError(f"'{name}' tem um valor não numérico.")
            if any(v is None for v in p[:3]):
                raise ValueError(f"'{name}' tem coordenada vazia.")
        return value

    frames = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("t"), (int, float)):
            raise ValueError("Cada frame precisa do instante 't' em segundos.")
        hands = item.get("hands") or []
        if not isinstance(hands, list) or len(hands) > 2:
            raise ValueError("Campo 'hands' inválido.")
        frames.append(RawFrame(
            t=float(item["t"]),
            hands=[points(h, 21, 21, "hands") for h in hands],
            pose=points(item.get("pose"), 33, 33, "pose"),
            face=points(item.get("face"), 468, 478, "face"),
        ))
    return frames
