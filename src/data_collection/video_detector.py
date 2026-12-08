"""
Detecta maos, corpo e rosto em um arquivo de video (usado pelo script local).

Usa os mesmos arquivos .task do app. O painel web faz este mesmo passo no
navegador; as regras de conversao ficam em `video_samples`.
"""
from pathlib import Path
from typing import List, Tuple

from src.data_collection.video_samples import RawFrame

MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "mediapipe"
HAND_TASK = "hand_landmarker.task"
POSE_TASK = "pose_landmarker_lite.task"
FACE_TASK = "face_landmarker.task"


def detect_video(path: str, mirrored: bool, holistic: bool = True,
                 models_dir: Path = MODELS_DIR) -> Tuple[List[RawFrame], int, int]:
    """
    Devolve (frames, largura, altura).

    `mirrored`: o video ja' esta' espelhado (selfie). O espelho e' desfeito antes
    da deteccao, para o corpo e o rosto sairem com os lados certos.
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    def base(name):
        # Por buffer: o caminho pode ter acentos, que o MediaPipe nao abre.
        return python.BaseOptions(model_asset_buffer=(Path(models_dir) / name).read_bytes())

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Nao consegui abrir o video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    mode = vision.RunningMode.VIDEO
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=base(HAND_TASK), running_mode=mode, num_hands=2))
    pose = face = None
    if holistic:
        pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base(POSE_TASK), running_mode=mode))
        face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=base(FACE_TASK), running_mode=mode))

    def xyz(landmarks):
        return [[p.x, p.y, p.z] for p in landmarks]

    frames, width, height, n = [], 0, 0, 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if mirrored:
                image = cv2.flip(image, 1)
            height, width = image.shape[:2]
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ts = int(n * 1000 / fps)
            frame = RawFrame(t=n / fps, hands=[
                xyz(h) for h in hands.detect_for_video(mp_image, ts).hand_landmarks])
            if holistic:
                p = pose.detect_for_video(mp_image, ts).pose_landmarks
                f = face.detect_for_video(mp_image, ts).face_landmarks
                if p:
                    frame.pose = [[q.x, q.y, q.z, q.visibility] for q in p[0]]
                if f:
                    frame.face = xyz(f[0])
            frames.append(frame)
            n += 1
    finally:
        cap.release()
        for detector in (hands, pose, face):
            if detector is not None:
                detector.close()

    if not frames:
        raise ValueError("O video nao tem frames legiveis.")
    return frames, width, height
