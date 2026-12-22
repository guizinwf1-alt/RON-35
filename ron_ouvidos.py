import time
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

escuta_forcada = False


def ativar_escuta_agora():
    global escuta_forcada
    escuta_forcada = True
    print("[OUVIDOS] Escuta ativada manualmente pelo botão!")


print("[OUVIDOS] Carregando modelo de audição (Whisper)...")
modelo_whisper = WhisperModel("small", device="cpu", compute_type="int8")


def _encontrar_mic_droidcam():
    dispositivos = sd.query_devices()
    for idx, dev in enumerate(dispositivos):
        if dev["max_input_channels"] > 0 and "droidcam" in dev["name"].lower():
            print(f"[OUVIDOS] Microfone DroidCam conectado: {dev['name']}")
            return idx
    padrao = sd.default.device[0]
    print(f"[OUVIDOS] Usando microfone padrão: {dispositivos[padrao]['name']}")
    return None


ID_MIC = _encontrar_mic_droidcam()

TAXA_AMOSTRAGEM = 16000
LIMIAR_SILENCIO = 0.005  # Aumentado levemente para ignorar ruído de fundo distante

ALUCINACOES_WHISPER = [
    "legendas pela comunidade",
    "legendas por",
    "amara.org",
    "obrigado por assistir",
    "inscreva-se no canal",
    "subtitles by",
    "paulo montenegro",
]


def _eh_alucinacao_repetitiva(texto):
    palavras = texto.lower().split()
    if len(palavras) >= 6:
        unicas = set(palavras)
        # Se mais de 70% da frase for a mesma palavra repetida, descarta
        if len(unicas) / len(palavras) < 0.30:
            return True
    return False


def ouvir_uma_frase(timeout_inicio=5.0, max_duracao=12.0):
    bloco_duracao = 0.25
    amostras_bloco = int(TAXA_AMOSTRAGEM * bloco_duracao)
    audio_gravado = []
    falando = False
    blocos_silencio = 0
    inicio_espera = time.time()

    with sd.InputStream(
        device=ID_MIC, samplerate=TAXA_AMOSTRAGEM, channels=1, dtype="float32"
    ) as stream:
        while True:
            pedaco, _ = stream.read(amostras_bloco)
            pedaco = pedaco.flatten()
            volume = float(np.sqrt(np.mean(pedaco**2)))

            if not falando:
                if volume > LIMIAR_SILENCIO:
                    falando = True
                    audio_gravado.append(pedaco)
                    blocos_silencio = 0
                elif (time.time() - inicio_espera) > timeout_inicio:
                    return ""
            else:
                audio_gravado.append(pedaco)
                if volume < LIMIAR_SILENCIO:
                    blocos_silencio += 1
                    if blocos_silencio >= 5:
                        break
                else:
                    blocos_silencio = 0

                if len(audio_gravado) * bloco_duracao >= max_duracao:
                    break

    if not audio_gravado:
        return ""

    audio_completo = np.concatenate(audio_gravado)
    segmentos, _ = modelo_whisper.transcribe(
        audio_completo,
        language="pt",
        vad_filter=True,
        condition_on_previous_text=False,  # Evita o Whisper entrar em loop repetindo palavras
        no_speech_threshold=0.65,
    )
    texto = " ".join(seg.text.strip() for seg in segmentos).strip()
    texto_min = texto.lower()

    if (
        not texto
        or len(texto) < 2
        or any(a in texto_min for a in ALUCINACOES_WHISPER)
        or _eh_alucinacao_repetitiva(texto)
    ):
        return ""

    return texto
