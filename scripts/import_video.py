"""
Transforma um video em amostras de treino.

Por padrao so' SIMULA: mostra quantas amostras sairiam e gera uma previa, sem
falar com o banco. Use --gravar para mandar as amostras pela mesma validacao da
coleta do app (as suspeitas vao para a quarentena).

    # selfie ja' espelhada (texto da roupa aparece invertido)
    python scripts/import_video.py "../Estatico Te Amo.mp4" --tipo static \
        --sinal "TE AMO" --dataset VIDEO_HOLISTICO --espelhado --previa previa.jpg

    # video de camera comum, sinal de uma mao, so' o trecho de 1 a 9 s
    python scripts/import_video.py "../Dinamico Z.mp4" --tipo dynamic \
        --sinal Z --dataset BASICO_HOLISTICO --uma-mao --inicio 1 --fim 9

Precisa de opencv-python e mediapipe (requirements.txt).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_collection.video_detector import detect_video  # noqa: E402
from src.data_collection.video_samples import APP_ASPECT, VideoOptions, build_samples  # noqa: E402

HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
              (18, 19), (19, 20), (0, 17)]


def save_preview(plan, path: str, count: int = 8) -> None:
    """Desenha, no quadro 3:4 do app, o que o modelo vai receber."""
    import cv2
    import numpy as np

    height, width = 400, int(400 * APP_ASPECT)
    step = max(1, len(plan.samples) // count)
    tiles = []
    for sample in plan.samples[::step][:count]:
        tile = np.zeros((height, width, 3), np.uint8)
        for k, frame in enumerate(sample):  # dinamico: rastro dos 15 frames
            shade = int(255 * (k + 1) / len(sample))
            for hand in frame.hands:
                pts = [(int(p.x * width), int(p.y * height)) for p in hand]
                for a, b in HAND_BONES:
                    cv2.line(tile, pts[a], pts[b], (shade, shade, 0), 1)
            for p in (frame.pose or [])[:25]:
                cv2.circle(tile, (int(p.x * width), int(p.y * height)), 1, (0, shade, shade), -1)
        cv2.rectangle(tile, (0, 0), (width - 1, height - 1), (60, 60, 60), 1)
        tiles.append(tile)
    if tiles:
        cv2.imencode(Path(path).suffix or ".jpg", np.hstack(tiles))[1].tofile(path)
        print(f"Previa salva em {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Importa um video como amostras de treino.")
    ap.add_argument("video")
    ap.add_argument("--tipo", required=True, choices=["static", "dynamic"])
    ap.add_argument("--sinal", required=True, help="rotulo (ex.: Z, 'TE AMO')")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--espelhado", action="store_true", help="o video ja' esta' espelhado (selfie)")
    ap.add_argument("--uma-mao", action="store_true", help="ignora a mao parada")
    ap.add_argument("--so-maos", action="store_true", help="sem corpo e rosto (hands_v1)")
    ap.add_argument("--inicio", type=float, default=0.0)
    ap.add_argument("--fim", type=float)
    ap.add_argument("--taxas", type=float, nargs="+", help="amostras por segundo")
    ap.add_argument("--passo", type=int, default=5, help="passo entre janelas dinamicas")
    ap.add_argument("--previa", help="imagem com os pontos que serao usados")
    ap.add_argument("--json", help="salva os vetores num arquivo local")
    ap.add_argument("--gravar", action="store_true", help="grava no Supabase (padrao: so' simula)")
    ap.add_argument("--user-id", help="dono das amostras (ranking)")
    args = ap.parse_args()

    print(f"Lendo {args.video} ...")
    frames, width, height = detect_video(args.video, mirrored=args.espelhado, holistic=not args.so_maos)
    opts = VideoOptions(
        kind=args.tipo, width=width, height=height,
        holistic=not args.so_maos, one_hand=args.uma_mao, start=args.inicio, end=args.fim,
        rates=tuple(args.taxas) if args.taxas else None, stride=args.passo,
    )
    plan = build_samples(frames, opts)
    s = plan.stats
    print(f"{width}x{height}, {s['video_frames']} frames; {s['frames_usable']} aproveitaveis "
          f"de {s['frames_in_range']} no trecho; {s['still_windows']} janelas paradas descartadas.")
    print(f"Amostras de {args.sinal.upper()}: {s['samples']}")

    if args.previa:
        save_preview(plan, args.previa)
    if args.json:
        from src.data_collection import holistic_features as hf
        from src.data_collection.static_collector import StaticCollector

        def vector(sample):
            if args.tipo == "static" and args.so_maos:
                return StaticCollector().landmarks_to_features(sample[0].hands[0])
            schema = hf.SCHEMA_HANDS_V1 if args.so_maos else hf.SCHEMA_HOLISTIC_V1
            return [v for frame in sample for v in hf.build_frame_vector(frame, schema)]

        rows = [{"label": args.sinal.upper(), "features": vector(x)} for x in plan.samples]
        Path(args.json).write_text(json.dumps(rows), encoding="utf-8")
        print(f"Vetores salvos em {args.json}")

    if not args.gravar:
        print("Simulacao: nada foi gravado. Use --gravar para enviar.")
        return
    if not plan.samples:
        sys.exit("Nenhuma amostra para gravar.")

    from src.services.video_import import dataset_conflict, save_plan

    conflict = dataset_conflict(args.dataset, args.tipo, not args.so_maos)
    if conflict:
        sys.exit("ERRO: " + conflict)
    result = save_plan(plan, args.tipo, args.sinal, args.dataset, args.user_id, wait_seconds=600)
    print(f"Aceitas: {result['accepted']} | quarentena: {result['suspect']} | "
          f"rejeitadas: {result['rejected']} | erros: {result['error']} | pendentes: {result['pending']}")
    for message in result["errors"]:
        print("  -", message)


if __name__ == "__main__":
    main()
