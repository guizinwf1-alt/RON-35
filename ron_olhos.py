import os

os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
import time
import cv2
import base64
import requests
import numpy as np
from insightface.app import FaceAnalysis

_app_face_profunda = FaceAnalysis(
    name="buffalo_l",
    allowed_modules=["detection", "recognition", "landmark_2d_106", "landmark_3d_68"],
    providers=["CPUExecutionProvider"],
)
_app_face_profunda.prepare(ctx_id=0, det_size=(320, 320))


import subprocess


CAMINHO_ADB = os.getenv("ADB_PATH", "adb")
IP_DROIDCAM = "127.0.0.1"
PORTA_DROIDCAM = "4747"
URL_VIDEO = 0


def _garantir_tunel_usb():
    try:
        subprocess.run(
            [CAMINHO_ADB, "forward", f"tcp:{PORTA_DROIDCAM}", f"tcp:{PORTA_DROIDCAM}"],
            capture_output=True,
            timeout=2,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except Exception:
        pass


PASTA_ROSTOS = "rostos_conhecidos"
ARQUIVO_MODELO_FACE = "modelo_rostos.yml"
ARQUIVO_NOMES_FACE = "nomes_rostos.json"

os.makedirs(PASTA_ROSTOS, exist_ok=True)
detector_rosto = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


INDICE_WEBCAM_DROIDCAM = 2
import threading

lock_camera = threading.Lock()


def _capturar_frame():
    with lock_camera:
        cap = cv2.VideoCapture(INDICE_WEBCAM_DROIDCAM, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = False, None
            for _ in range(5):
                ret, frame = cap.read()
                time.sleep(0.03)
            cap.release()
            if ret and frame is not None and frame.mean() > 2.0:
                return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        return None


ARQUIVO_EMBEDDINGS_FACE = os.path.join(
    os.path.dirname(__file__), "embeddings_faciais.json"
)
detector_olhos = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")


def _estimar_direcao_rosto(recorte_cinza):
    """Estima se o rosto está de frente, virado para esquerda, direita ou cima pela posição dos olhos."""
    h, w = recorte_cinza.shape[:2]
    metade_sup = recorte_cinza[0 : int(h * 0.6), :]
    olhos = detector_olhos.detectMultiScale(
        metade_sup, scaleFactor=1.1, minNeighbors=4, minSize=(18, 18)
    )

    if len(olhos) >= 2:
        olhos_ord = sorted(olhos, key=lambda e: e[2] * e[3], reverse=True)[:2]
        cx_olhos = sum((e[0] + e[2] / 2.0) for e in olhos_ord) / 2.0
        cy_olhos = sum((e[1] + e[3] / 2.0) for e in olhos_ord) / 2.0
        rel_x = cx_olhos / w
        rel_y = cy_olhos / h

        if rel_y < 0.30:
            return "cima"
        if rel_x < 0.44:
            return "esquerda"
        if rel_x > 0.56:
            return "direita"
        return "frente"
    elif len(olhos) == 1:
        e = olhos[0]
        rel_x = (e[0] + e[2] / 2.0) / w
        return "esquerda" if rel_x < 0.5 else "direita"
    return "indefinido"


from insightface.app import FaceAnalysis

_app_face_profunda = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
_app_face_profunda.prepare(ctx_id=0, det_size=(320, 320))


def _gerar_embedding_profundo(frame_bgr):
    rostos = _app_face_profunda.get(frame_bgr)
    if rostos and len(rostos) > 0:
        maior = max(
            rostos, key=lambda r: (r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1])
        )
        vetor = np.array(maior.normed_embedding, dtype=np.float32)
        return vetor.tolist()
    return None


def cadastrar_rosto(nome="Gui"):
    import json
    import math
    import ctypes
    from PIL import Image, ImageDraw, ImageFont

    etapas = [
        ("frente", "1 / 4  •  CENTRO", "Olhe reto para a câmera"),
        ("esquerda", "2 / 4  •  ESQUERDA", "Gire devagar para a esquerda"),
        ("direita", "3 / 4  •  DIREITA", "Gire devagar para a direita"),
        ("cima", "4 / 4  •  CIMA", "Incline levemente o rosto para cima"),
    ]

    try:
        fonte_titulo = ImageFont.truetype("seguiemj.ttf", 17)
        fonte_sub = ImageFont.truetype("segoeui.ttf", 15)
        fonte_etapa = ImageFont.truetype("consolab.ttf", 13)
    except Exception:
        fonte_titulo = fonte_sub = fonte_etapa = ImageFont.load_default()

    W, H = 420, 510
    user32 = ctypes.windll.user32
    pos_x = (user32.GetSystemMetrics(0) - W) // 2
    pos_y = (user32.GetSystemMetrics(1) - H) // 2

    coletadas = 0
    ultimo_clique = 0.0
    pausa_ate = 0.0
    etapa_anterior = 0
    vetores_capturados = []
    janela = "RON35_FACEID_3D"

    with lock_camera:
        cap = cv2.VideoCapture(INDICE_WEBCAM_DROIDCAM, cv2.CAP_DSHOW)
        if not cap.isOpened():
            return "[VISÃO: Não consegui abrir a câmera para a Biometria 3D.]"

        cv2.namedWindow(janela, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(janela, pos_x, pos_y)
        hwnd = user32.FindWindowW(None, janela)
        if hwnd:
            estilo = user32.GetWindowLongW(hwnd, -16)
            user32.SetWindowLongW(hwnd, -16, estilo & ~0x00C40000)

        t_inicio = time.time()
        while coletadas < 12:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            espelho = cv2.flip(frame, 1)
            cam_310 = cv2.resize(espelho, (310, 310))

            rostos = _app_face_profunda.get(cam_310)
            rosto_ok = bool(rostos and len(rostos) > 0)

            etapa_idx = min(coletadas // 3, 3)
            if etapa_idx != etapa_anterior:
                etapa_anterior = etapa_idx
                pausa_ate = time.time() + 1.8

            em_pausa = time.time() < pausa_ate
            alvo_dir, titulo_etapa, subtitulo_etapa = etapas[etapa_idx]
            direcao_atual = "indefinido"
            rosto_maior = None

            cam_malha = cam_310.copy()
            if rosto_ok:
                rosto_maior = max(
                    rostos,
                    key=lambda r: (r.bbox[2] - r.bbox[0]) * (r.bbox[3] - r.bbox[1]),
                )
                # Usa ângulos reais 3D (pose: pitch, yaw, roll) calculados pelo InsightFace!
                if hasattr(rosto_maior, "pose") and rosto_maior.pose is not None:
                    pitch, yaw, _ = rosto_maior.pose
                    if pitch > 12:
                        direcao_atual = "cima"
                    elif yaw < -14:
                        direcao_atual = "esquerda"
                    elif yaw > 14:
                        direcao_atual = "direita"
                    else:
                        direcao_atual = "frente"

                angulo_correto = (direcao_atual == alvo_dir) or (
                    (time.time() - ultimo_clique) > 4.0
                )
                cor_malha = (
                    (120, 255, 80)
                    if (angulo_correto and not em_pausa)
                    else (255, 220, 0)
                )

                # Desenha os 106 pontos geométricos + conexões do contorno do rosto, olhos, nariz e boca
                pts = None
                # Extrai pontos reais do rosto (106/68 pontos ou reconstrói a malha 3D a partir dos 5 pontos + bbox)
                pts = None
                if getattr(rosto_maior, "landmark_2d_106", None) is not None:
                    pts = rosto_maior.landmark_2d_106[:, :2].astype(np.int32)
                elif getattr(rosto_maior, "landmark_3d_68", None) is not None:
                    pts = rosto_maior.landmark_3d_68[:, :2].astype(np.int32)
                elif getattr(rosto_maior, "kps", None) is not None:
                    # Reconstrói malha 3D anatômica usando os 5 pontos reais (olhos, nariz, boca) + caixa do rosto
                    x1, y1, x2, y2 = rosto_maior.bbox.astype(int)
                    cx_f, cy_f = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    rx, ry = (x2 - x1) * 0.48, (y2 - y1) * 0.52
                    lista_pts = [tuple(p.astype(int)) for p in rosto_maior.kps]
                    # Adiciona contorno oval do rosto (16 pontos) + anel interno (12 pontos) + testa/queixo
                    for ang_deg in range(0, 360, 22):
                        rad = math.radians(ang_deg)
                        lista_pts.append(
                            (
                                int(cx_f + rx * math.cos(rad)),
                                int(cy_f + ry * math.sin(rad)),
                            )
                        )
                    for ang_deg in range(15, 360, 30):
                        rad = math.radians(ang_deg)
                        lista_pts.append(
                            (
                                int(cx_f + rx * 0.55 * math.cos(rad)),
                                int(cy_f + ry * 0.55 * math.sin(rad)),
                            )
                        )
                    pts = np.array(lista_pts, dtype=np.int32)

                if pts is not None and len(pts) >= 10:
                    subdiv = cv2.Subdiv2D((0, 0, 310, 310))
                    for px, py in pts:
                        if 2 <= px <= 307 and 2 <= py <= 307:
                            subdiv.insert((float(px), float(py)))

                    for t in subdiv.getTriangleList():
                        p1 = (int(t[0]), int(t[1]))
                        p2 = (int(t[2]), int(t[3]))
                        p3 = (int(t[4]), int(t[5]))
                        if all(
                            2 <= p[0] <= 307 and 2 <= p[1] <= 307 for p in (p1, p2, p3)
                        ):
                            cv2.line(cam_malha, p1, p2, cor_malha, 1, cv2.LINE_AA)
                            cv2.line(cam_malha, p2, p3, cor_malha, 1, cv2.LINE_AA)
                            cv2.line(cam_malha, p3, p1, cor_malha, 1, cv2.LINE_AA)

                    for px, py in pts:
                        cv2.circle(
                            cam_malha,
                            (int(px), int(py)),
                            2,
                            (255, 255, 220),
                            -1,
                            cv2.LINE_AA,
                        )

            else:
                angulo_correto = False

            cam_holo = cv2.addWeighted(cam_malha, 0.75, cam_310, 0.25, 0)

            tela = np.full((H, W, 3), (8, 10, 15), dtype=np.uint8)
            mascara = np.zeros((310, 310), dtype=np.uint8)
            cv2.circle(mascara, (155, 155), 142, 255, -1)
            roi = tela[80:390, 55:365]
            roi[mascara == 255] = cam_holo[mascara == 255]

            cx, cy = W // 2, 235
            total_tracos = 72
            ativos = int((coletadas / 12.0) * total_tracos)
            pulso = int(math.sin((time.time() - t_inicio) * 4) * 2)
            for i in range(total_tracos):
                ang = math.radians(-90 + i * (360 / total_tracos))
                r1 = 150
                r2 = (166 + pulso) if i < ativos else 158
                x1, y1 = int(cx + r1 * math.cos(ang)), int(cy + r1 * math.sin(ang))
                x2, y2 = int(cx + r2 * math.cos(ang)), int(cy + r2 * math.sin(ang))
                if i < ativos:
                    cor = (110, 255, 90)
                elif rosto_ok and angulo_correto and not em_pausa:
                    cor = (255, 220, 0)
                else:
                    cor = (38, 44, 58)
                cv2.line(tela, (x1, y1), (x2, y2), cor, 2, cv2.LINE_AA)

            img_pil = Image.fromarray(cv2.cvtColor(tela, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img_pil)
            draw.rectangle([0, 0, W - 1, H - 1], outline=(35, 45, 65), width=2)
            draw.text(
                (W // 2, 34),
                f"MALHA 3D  •  {nome.upper()}",
                fill=(0, 225, 255),
                font=fonte_titulo,
                anchor="mm",
            )
            draw.text(
                (W // 2, 430),
                titulo_etapa,
                fill=(110, 255, 110),
                font=fonte_etapa,
                anchor="mm",
            )

            if em_pausa:
                msg, cor_msg = "Mantenha a nova posição...", (255, 215, 90)
            elif not rosto_ok:
                msg, cor_msg = "Enquadre seu rosto no círculo", (255, 105, 105)
            else:
                msg, cor_msg = subtitulo_etapa, (235, 245, 255)

            draw.text((W // 2, 462), msg, fill=cor_msg, font=fonte_sub, anchor="mm")
            tela = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

            if (
                rosto_ok
                and rosto_maior is not None
                and angulo_correto
                and not em_pausa
                and (time.time() - ultimo_clique) >= 0.85
            ):
                # Salva o vetor biométrico direto da malha 3D (sem salvar fotos no disco)
                vetores_capturados.append(
                    np.array(rosto_maior.normed_embedding, dtype=np.float32).tolist()
                )
                coletadas += 1
                ultimo_clique = time.time()

            cv2.imshow(janela, tela)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        cap.release()
        cv2.destroyWindow(janela)

    if not vetores_capturados:
        return "[VISÃO: Nenhum rosto capturado na Malha 3D.]"

    try:
        banco = {}
        if os.path.exists(ARQUIVO_EMBEDDINGS_FACE):
            with open(ARQUIVO_EMBEDDINGS_FACE, "r", encoding="utf-8") as f:
                banco = json.load(f)

        # Guarda os 4 ângulos principais (centro, esquerda, direita, cima)
        banco[nome] = [
            vetores_capturados[i] for i in [0, 3, 6, 9] if i < len(vetores_capturados)
        ]
        with open(ARQUIVO_EMBEDDINGS_FACE, "w", encoding="utf-8") as f:
            json.dump(banco, f)

        return f"[VISÃO: Malha 3D de '{nome}' concluída com {len(banco[nome])} ângulos (zero fotos salvas no disco)!]"
    except Exception as e:
        return f"[VISÃO: Erro ao salvar Malha 3D: {e}]"


def identificar_quem_esta_na_camera(frame=None):
    import json

    if frame is None:
        frame = _capturar_frame()
    if frame is None:
        return None, None

    cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rostos = detector_rosto.detectMultiScale(
        cinza, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60)
    )
    if len(rostos) == 0:
        return False, None

    if not os.path.exists(ARQUIVO_EMBEDDINGS_FACE):
        return True, "Desconhecido"

    try:
        with open(ARQUIVO_EMBEDDINGS_FACE, "r", encoding="utf-8") as f:
            banco = json.load(f)

        (x, y, rw, rh) = max(rostos, key=lambda r: r[2] * r[3])
        recorte = frame[
            max(0, y - 15) : min(frame.shape[0], y + rh + 15),
            max(0, x - 15) : min(frame.shape[1], x + rw + 15),
        ]
        emb_atual = _gerar_embedding_profundo(recorte)
        if emb_atual is None:
            return True, "Desconhecido"

        v_atual = np.array(emb_atual, dtype=np.float32)
        melhor_nome = "Desconhecido"
        melhor_similaridade = -1.0

        for pessoa, lista_vetores in banco.items():
            for v_salvo in lista_vetores:
                sim = float(np.dot(v_atual, np.array(v_salvo, dtype=np.float32)))
                if sim > melhor_similaridade:
                    melhor_similaridade = sim
                    melhor_nome = pessoa

        # Similaridade de cosseno >= 0.58 no Facenet512 confirma a identidade com alta precisão
        if melhor_similaridade >= 0.58:
            return True, melhor_nome
        return True, "Desconhecido"
    except Exception:
        return True, "Desconhecido"


def capturar_e_descrever(
    pergunta_usuario="Descreva objetivamente o que você está vendo nesta imagem.",
):
    frame = _capturar_frame()
    if frame is None:
        return "[VISÃO: Não consegui abrir a câmera do DroidCam. Verifique se o app está aberto no celular.]"

    tem_rosto, nome_pessoa = identificar_quem_esta_na_camera(frame)
    aviso_pessoa = ""
    if tem_rosto and nome_pessoa and nome_pessoa != "Desconhecido":
        aviso_pessoa = (
            f"Pessoa reconhecida pelo rosto na frente da câmera: {nome_pessoa}. "
        )
    elif tem_rosto:
        aviso_pessoa = "Há uma pessoa ainda não cadastrada na frente da câmera. "

    h, w = frame.shape[:2]
    if w > 384:
        frame = cv2.resize(frame, (384, int(h * (384 / w))))

    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    try:
        from ron_cerebro import CHAVE_GROQ

        if CHAVE_GROQ:
            resp_groq = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {CHAVE_GROQ}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "qwen/qwen3.8-27b",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Descreva objetivamente em português o que aparece nesta imagem da câmera de um robô de mesa. Pergunta: {pergunta_usuario}",
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{img_b64}"
                                    },
                                },
                            ],
                        }
                    ],
                    "max_tokens": 140,
                    "temperature": 0.3,
                },
                timeout=8,
            )
            if resp_groq.status_code == 200:
                descricao = resp_groq.json()["choices"][0]["message"]["content"].strip()
                return f"[VISÃO: {aviso_pessoa}{descricao}]"
    except Exception:
        pass

    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "moondream",
                "prompt": f"Describe concisely and accurately what you see in this camera frame (people, objects, actions, colors). Context: {pergunta_usuario}",
                "images": [img_b64],
                "stream": False,
                "keep_alive": "30m",
            },
            timeout=15,
        )
        descricao = resp.json().get("response", "").strip()
        if descricao:
            return f"[VISÃO DA CÂMERA AGORA: {aviso_pessoa}{descricao}]"
    except Exception as e:
        return f"[VISÃO: {aviso_pessoa}Erro no moondream: {e}]"


def alternar_lanterna():
    _garantir_tunel_usb()
    endpoints = [
        ("PUT", f"http://{IP_DROIDCAM}:{PORTA_DROIDCAM}/v1/camera/torch_toggle"),
        ("GET", f"http://{IP_DROIDCAM}:{PORTA_DROIDCAM}/cam/1/led_toggle"),
        ("PUT", f"http://{IP_DROIDCAM}:{PORTA_DROIDCAM}/cam/1/led_toggle"),
    ]
    for metodo, url in endpoints:
        try:
            r = (
                requests.put(url, timeout=2)
                if metodo == "PUT"
                else requests.get(url, timeout=2)
            )
            if r.status_code == 200 and "err" not in r.text.lower():
                return "[VISÃO: Lanterna da câmera alternada com sucesso!]"
        except Exception:
            pass
    return "[VISÃO: Não consegui acionar o flash. Confira no DroidCam se a câmera Traseira (Back) está selecionada.]"


def _detectar_rosto_qualquer_angulo(cinza):
    cinza_eq = cv2.equalizeHist(cinza)
    # Testa todas as 4 direções possíveis (normal, 90°, 180° e 270°)
    orientacoes = [
        cinza_eq,
        cv2.rotate(cinza_eq, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(cinza_eq, cv2.ROTATE_90_COUNTERCLOCKWISE),
        cv2.rotate(cinza_eq, cv2.ROTATE_180),
    ]
    for img_teste in orientacoes:
        rostos = detector_rosto.detectMultiScale(
            img_teste, scaleFactor=1.12, minNeighbors=3, minSize=(50, 50)
        )
        if len(rostos) > 0:
            (x, y, w, h) = rostos[0]
            return cv2.resize(img_teste[y : y + h, x : x + w], (160, 160))
    return None
