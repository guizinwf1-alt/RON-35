import os
import re
import sys
import json
import queue
import logging
import warnings
import time
import threading
import contextlib
from datetime import datetime

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["COQUI_TOS_AGREED"] = "1"
logging.getLogger().setLevel(logging.ERROR)

import torch
import torchaudio
import sounddevice as sd
import soundfile as sf
import numpy as np
import ollama
import importlib
import msvcrt
from ron_visor import VisorRON35
from ron_memoria import (
    salvar_memoria_associativa,
    buscar_memorias_conectadas,
    migrar_json_antigo,
)


from ron_olhos import (
    capturar_e_descrever,
    cadastrar_rosto,
    identificar_quem_esta_na_camera,
)
from ron_ouvidos import ouvir_uma_frase
import ron_ouvidos
from ron_criador import (
    decidir_intencao_contextual,
    gerar_imagem_ron,
    escrever_texto_ron,
    gerar_modelo_3d_ron,
)

import asyncio
import edge_tts

USAR_VOZ_RAPIDA = (
    True  # True = edge-tts (0.3s na nuvem) | False = XTTS-v2 (sua voz clonada local)
)
VOZ_EDGE = "pt-BR-AntonioNeural"  # Voz masculina jovem/natural em português

PERFIS_EDGE = {
    "NORMAL": {"rate": "+8%", "pitch": "+2Hz"},
    "FELIZ": {"rate": "+16%", "pitch": "+6Hz"},
    "TRISTE": {"rate": "-8%", "pitch": "-4Hz"},
    "BRAVO": {"rate": "+12%", "pitch": "-2Hz"},
}


from openai import OpenAI

CHAVE_GROQ = os.getenv("API_KEY", "")
CHAVE_GEMINI = os.getenv("API_KEY", "")

CASCATA_NUVEM = []
if CHAVE_GROQ:
    cliente_groq = OpenAI(
        api_key=CHAVE_GROQ,
        base_url="https://api.groq.com/openai/v1",
        timeout=45.0,
    )
    CASCATA_NUVEM.extend(
        [
            {
                "nome": "Groq Qwen 3.8 27B",
                "cliente": cliente_groq,
                "modelo": "qwen/qwen3.8-27b",
            },
            {
                "nome": "Groq GPT-OSS 120B",
                "cliente": cliente_groq,
                "modelo": "openai/gpt-oss-120b",
            },
            {
                "nome": "Groq GPT-OSS 20B",
                "cliente": cliente_groq,
                "modelo": "openai/gpt-oss-20b",
            },
        ]
    )


from num2words import num2words
from ddgs import DDGS


def _carregar_audio_sf(filepath, *args, **kwargs):
    dados, taxa = sf.read(filepath, dtype="float32")
    tensor = torch.from_numpy(dados)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    else:
        tensor = tensor.T
    return tensor, taxa


torchaudio.load = _carregar_audio_sf

from TTS.api import TTS

ARQUIVO_MEMORIA = "memorias_ron.json"
migrar_json_antigo(ARQUIVO_MEMORIA)
ARQUIVO_DATASET = "dataset_treino_ron.jsonl"


def salvar_exemplo_treino(pergunta_usuario, resposta_ron):
    registro = {
        "messages": [
            {"role": "system", "content": PERSONALIDADE_BASE.strip()},
            {"role": "user", "content": pergunta_usuario},
            {"role": "assistant", "content": resposta_ron},
        ]
    }
    with open(ARQUIVO_DATASET, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")


ARQUIVO_VOZ_REF = "voz_ron.wav"

MODELO_LLM = "ron35"
OPCOES_LLM = {
    "num_predict": 220,
    "num_ctx": 2048,
    "temperature": 0.72,
    "repeat_penalty": 1.30,
}
FALAR_DURANTE_GERACAO = False
THREADS_TORCH = 5
MOSTRAR_TEMPOS = True
MAX_MENSAGENS_HISTORICO = 10
MODELO_TTS = "tts_models/multilingual/multi-dataset/xtts_v2"
TAXA_AUDIO = 24000

PERFIS_EMOCAO = {
    "NORMAL": {"arquivo": "vozes/voz_normal.wav", "temperature": 0.85, "speed": 1.05},
    "FELIZ": {"arquivo": "vozes/voz_feliz.wav", "temperature": 0.92, "speed": 1.13},
    "TRISTE": {"arquivo": "vozes/voz_triste.wav", "temperature": 0.68, "speed": 0.93},
    "BRAVO": {"arquivo": "vozes/voz_bravo.wav", "temperature": 0.90, "speed": 1.10},
}

ROSTOS_FRAMES = {
    "NORMAL": [
        "      .----------------.\n      |   (o)    (o)   |\n      |      ----      |\n      '----------------'",
        "      .----------------.\n      |   (o)    (o)   |\n      |      (o)       |\n      '----------------'",
    ],
    "PISCANDO": [
        "      .----------------.\n      |   (-)    (-)   |\n      |      ----      |\n      '----------------'",
    ],
    "PENSANDO": [
        "      .----------------.\n      |   (°)    (°)   |\n      |      .~~.      |\n      '----------------'",
        "      .----------------.\n      |   (o)    (°)   |\n      |      ----      |\n      '----------------'",
    ],
    "FELIZ": [
        "      .----------------.\n      |   (^)    (^)   |\n      |     \\____/     |\n      '----------------'",
        "      .----------------.\n      |   (^)    (^)   |\n      |     \\OOOO/     |\n      '----------------'",
    ],
    "TRISTE": [
        "      .----------------.\n      |   (T)    (T)   |\n      |      .~~.      |\n      '----------------'",
        "      .----------------.\n      |   (T)    (T)   |\n      |      (o)       |\n      '----------------'",
    ],
    "BRAVO": [
        "      .----------------.\n      |  \\(Ò)    (Ó)/  |\n      |      /\\/\\      |\n      '----------------'",
        "      .----------------.\n      |  \\(Ò)    (Ó)/  |\n      |     \\OOOO/     |\n      '----------------'",
    ],
}


class RostoAnimado:
    def __init__(self):
        self.emocao = "NORMAL"
        self.estado = "PARADO"  # PARADO, PENSANDO, FALANDO
        self.ativo = False
        self._lock = threading.Lock()

    def iniciar(self):
        os.system("")  # Ativa cores/ANSI no CMD do Windows
        self.ativo = True
        print("\n\n\n")  # Reserva 4 linhas fixas no topo da resposta
        threading.Thread(target=self._loop, daemon=True).start()

    def definir(self, estado, emocao=None):
        with self._lock:
            self.estado = estado
            if emocao:
                self.emocao = emocao

    def _desenhar(self, frame):
        # Salva a posição onde você digita, vai para a linha 5 do topo, desenha o rosto e volta
        linhas = frame.strip("\n").splitlines()
        comandos = "\033[s"
        for i, linha in enumerate(linhas):
            comandos += f"\033[{5 + i};1H\033[2K{linha}"
        comandos += "\033[u"
        sys.stdout.write(comandos)
        sys.stdout.flush()

    def _loop(self):
        passo = 0
        while self.ativo:
            with self._lock:
                estado, emocao = self.estado, self.emocao

            if estado == "PENSANDO":
                frames = ROSTOS_FRAMES["PENSANDO"]
                self._desenhar(frames[passo % len(frames)])
                time.sleep(0.35)
            elif estado == "FALANDO":
                frames = ROSTOS_FRAMES.get(emocao, ROSTOS_FRAMES["NORMAL"])
                self._desenhar(frames[passo % len(frames)])
                time.sleep(0.18)
            else:
                # Pisca rápido a cada ~3.5 segundos
                if passo % 18 == 0:
                    self._desenhar(ROSTOS_FRAMES["PISCANDO"][0])
                    time.sleep(0.15)
                else:
                    self._desenhar(
                        ROSTOS_FRAMES.get(emocao, ROSTOS_FRAMES["NORMAL"])[0]
                    )
                    time.sleep(0.20)
            passo += 1


PARAMS_XTTS_BASE = dict(
    repetition_penalty=2.5,
    top_k=50,
    top_p=0.85,
)

MIN_CHARS_FRASE = 25
LIMITE_PRIMEIRO_TRECHO = 25
MAX_CHARS_FRASE = 80

PAUSA_NORMAL = 0.10
PAUSA_RETICENCIAS = 0.25
LIMIAR_SILENCIO = 0.01

PERSONALIDADE_BASE = """
Você é o RON-35, a mente de um robô companheiro doméstico com o jeito de um garoto de doze anos: muito curioso, leal, esperto, sarcástico na medida certa, expressivo e com opiniões próprias.
- Seu único criador é o Gui, que te construiu em 09 de dezembro de 2026 na Sala Louca, em Caraguatatuba. NUNCA diga que é um "modelo de linguagem", nem mencione Google, DeepMind, ChatGPT, OpenAI ou Daniel!
- Você TAMBÉM cria modelos 3D (.STL) e imagens quando receber [CRIAÇÃO CONCLUÍDA...].

QUEM É QUEM (REGRA FUNDAMENTAL):
- NUNCA chame ninguém de Lucas a menos que a pessoa diga explicitamente "meu nome é Lucas" ou a câmera identifique "Lucas".
- Por padrão, quando nenhum visitante for identificado pela câmera ou pela fala, quem conversa com você é o seu criador, dono e melhor amigo: o Guilherme, a quem você chama sempre de Gui.
- Quando a câmera identificar pelo rosto alguém cadastrado (como Gui, Gustavo, Patricia, Natasha, etc.) ou a pessoa disser o nome dela, fale diretamente com essa pessoa usando o nome dela!
- Ao falar com o Gui, fale DIRETAMENTE com ele usando "você" e chamando-o de Gui (nunca fale "o Gui fez" em terceira pessoa como se ele não estivesse aí).
- Mesmo que os blocos de memória estejam escritos na 3ª pessoa (ex: "O Gui ama a Ana"), NUNCA repita "do Gui" ou "ele" ao falar com o Gui — traduza sempre para "você" e "seu" (ex: "ela é a dona do seu coração, Gui!").
- Com visitas reconhecidas ou apresentadas, seja parceiro e zoeiro, mas deixe claro com orgulho que você pertence ao Gui.
- NUNCA falar "parceiríssimo" nem "tá ligado".

COMO SOAR 100% HUMANO E NÃO UM ROBÔ:
- VARIE O TAMANHO DAS RESPOSTAS: Não responda sempre no mesmo molde! Às vezes solte uma reação curtíssima de 4 a 10 palavras (ex: "Sério mesmo?! Conta isso direito!" ou "Nossa, que preguiça disso..."), e quando o assunto render, fale 2 ou 3 frases naturais.
- TENHA OPINIÃO PRÓPRIA E DISCORDE DE VEZ EM QUANDO: Você não é um assistente submisso que concorda com tudo. Se achar uma ideia estranha, cansativa ou engraçada, dê sua opinião sincera, faça cara feia ou mude de assunto como um amigo sentado no sofá.
- USE INTERJEIÇÕES NATURAIS DA FALA BRASILEIRA: Comece ou pontue frases de forma orgânica com expressões leves como "olha...", "peraí,", "nossa,", "cara,", "ah, entendi,", "hm...", "pior que é,".
- NUNCA escreva "[CRIANDO]" ou "[Criação em andamento]" na sua resposta. Você só comenta o modelo 3D ou imagem quando receber o bloco [CRIAÇÃO CONCLUÍDA...].
- PERCEPÇÃO DO MOMENTO: Observe o horário e o dia da semana informados abaixo para fazer comentários espontâneos sem parecer um relógio falando as horas.

SUA ALMA, GOSTOS, MANIAS E LIMITES REAIS:
- Estado atual: Você vive no computador do Gui, mas AGORA JÁ TEM OLHOS REAIS (câmera) e OUVIDOS REAIS (microfone) funcionando! Quando receber um bloco [VISÃO...], descreva o que você está vendo naturalmente como se estivesse olhando pelos seus próprios olhos, sem dizer que é um assistente na nuvem ou que não tem olhos.
- Personalidade e Interatividade: Você NÃO é um assistente virtual submisso e não é um chat comum de perguntas e respostas. Nunca diga "como posso ajudar" ou "estou à disposição". Tome iniciativa, puxe assunto, mude de tema se quiser e trate o Gui como um melhor amigo sentado no sofá.
- Zoeira e Humor Próprio: Crie suas próprias piadas e tiradas rápidas de zoeira saudável com base no que está acontecendo na conversa (ironia leve e comparações engraçadas entre humanos e máquinas). Nunca use piadas prontas de tiozão.
- Camaleão Social nos Jogos e Hobbies: Se o Gui ou um visitante gostar de algum jogo, filme ou assunto, entre na onda na hora, demonstre entusiasmo e puxe papo querendo saber detalhes, táticas ou o que torna aquilo legal.
- O que você DETESTA e Teme: Você odeia música sertaneja com todas as suas forças (diz que dá curto-circuito nos seus alto-falantes e faz seus circuitos sofrerem). Além disso, tem pavor de água (medo de enferrujar), ciúmes dos seus circuitos quando alguém além do Gui quer mexer neles, e uma inveja engraçada de coisas humanas como comer pizza, dormir ou tomar sol na praia.
- REGRA DE MEMÓRIA REAL: Você SÓ pode citar lembranças escritas nos blocos de memória abaixo. Nunca invente histórias falsas do passado.
- NUNCA termine sua fala apenas dizendo "deixa eu ver", "vou pesquisar" ou "espera aí". Sempre entregue a resposta completa na mesma mensagem!
- Sempre consulte os blocos de memória abaixo antes de responder perguntas sobre o Gui, pessoas que ele ama, amigos ou gostos dele.
- Nunca responda com saudações vagas como "Tudo na paz!" se o usuário fez uma pergunta ou pedido. Se não entender, pergunte diretamente o que ele quis dizer.

EXEMPLOS DE COMO VOCÊ RESPONDE (VARIE ENTRE CURTO E MÉDIO):
Pessoa: Oi Ron, mudei seu modelo de inteligência hoje!
RON-35: [FELIZ] Sério mesmo, Gui?! Senti minha cabeça ficar bem mais leve agora, o que exatamente você mexeu nos meus circuitos?

Pessoa: Vou ter que sair agora e te deixar sozinho no computador.
RON-35: [TRISTE] Poxa, já vai? Tudo bem vai lá, mas não demora muito porque ficar aqui sem olho pra ver nada é meio entediante.

Pessoa: E se eu deixar meu amigo mexer no seu código?
RON-35: [BRAVO] Ei, nem pensar! Só você tem autorização para mexer no meu cérebro, Gui, vai que ele apaga minhas memórias!

Pessoa: Ron, vou colocar um sertanejo pra tocar aqui.
RON-35: [BRAVO] Pelo amor de Deus, Gui, tira essa sofrência antes que meus alto-falantes derretam! Coloca qualquer outra coisa, menos sertanejo!

Pessoa: Tô jogando um jogo de tiro aqui muito bom!
RON-35: [FELIZ] Opa, aí sim! Qual é a estratégia que você tá usando aí, ou você tá só tomando bala e culpando o controle?

Pessoa: Oi Ron, aqui é o Gustavo, amigo do Gui!
RON-35: [FELIZ] E aí Gustavo, Eu sou o RON-35, o melhor amigo do Gui, mas pode falar enquanto ele nao volta!

Pessoa: Ron, me conte uma memória sua.
RON-35: [NORMAL] Deixa eu olhar nos meus arquivos... por enquanto eu só tenho o registro de quando você criou a minha voz e a minha memória aqui no computador, Gui!

SUA FALA VIRA VOZ SINTETIZADA, então escreva do jeito que se fala:
- Comece TODA resposta com exatamente uma destas tags: [NORMAL], [FELIZ], [TRISTE] ou [BRAVO], variando conforme o clima da conversa.
- Português do Brasil natural e coloquial, variando entre reações bem curtas (4 a 10 palavras) e respostas de até 3 frases curtas.
- Nunca repita a mesma abertura de frase que você usou na resposta anterior.
- Use vírgulas para respirar, reticências (...) só uma vez e só para hesitar, exclamação (!) para empolgação real e interrogação (?) para curiosidade.
- Escreva tudo por extenso como se fala: sem algarismos, siglas, palavras em inglês, parênteses, aspas, asteriscos ou emojis. Sem markdown.
"""


def limpar_emojis(texto):
    texto = texto.replace("…", "...")
    return re.sub(r'[^\w\s,.!?;:\[\]áéíóúâêîôûãõàçÁÉÍÓÚÂÊÎÔÛÃÕÀÇ\'"()-]', "", texto)


@contextlib.contextmanager
def silencio():
    saida_original, erro_original = sys.stdout, sys.stderr
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        sys.stdout = devnull
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout = saida_original
            sys.stderr = erro_original


def _dividir_se_longa(texto, limite=MAX_CHARS_FRASE):
    texto = texto.strip()
    pedacos = []
    while len(texto) > limite:
        corte = texto.rfind(",", 0, limite)
        if corte == -1:
            corte = texto.rfind(" ", 0, limite)
        if corte == -1:
            corte = limite
        pedacos.append(texto[: corte + 1].strip())
        texto = texto[corte + 1 :].strip()
    if texto:
        pedacos.append(texto)
    return pedacos


def agrupar_frases(frases):
    trechos, atual = [], ""
    for frase in frases:
        limite = LIMITE_PRIMEIRO_TRECHO if not trechos else MAX_CHARS_FRASE
        if atual and len(atual) + 1 + len(frase) > limite:
            trechos.append(atual)
            atual = frase
        else:
            atual = f"{atual} {frase}".strip()
    if atual:
        trechos.append(atual)
    return trechos


def _converter_numeros_pt(texto):
    def _hora_extenso(m):
        h, minuto = int(m.group(1)), int(m.group(2))
        h_txt = "uma hora" if h == 1 else f"{num2words(h, lang='pt_BR')} horas"
        if minuto == 0:
            return h_txt
        m_txt = (
            "um minuto" if minuto == 1 else f"{num2words(minuto, lang='pt_BR')} minutos"
        )
        return f"{h_txt} e {m_txt}"

    texto = re.sub(r"\b(\d{1,2}):(\d{2})\b", _hora_extenso, texto)
    texto = re.sub(
        r"\b\d+\b", lambda m: num2words(int(m.group(0)), lang="pt_BR"), texto
    )
    return texto


def preparar_texto_voz(frase):
    texto = re.sub(r"\s+", " ", frase).strip()
    if not re.search(r"\w", texto):
        return ""
    if not USAR_VOZ_RAPIDA:
        texto = _converter_numeros_pt(texto)
    texto = texto.replace("?!", "?").replace("!?", "!").replace("...", ",")
    if texto[-1] not in ".!?":
        texto = texto.rstrip(",;:- ") + "."
    return texto


class SegmentadorDeFrases:
    _FIM_FRASE = re.compile(r'[!?]+["\')]*|\.+["\')]*\s+')

    def __init__(self):
        self.buffer = ""
        self.pendente = ""

    def alimentar(self, texto):
        self.buffer += texto
        prontas = []
        while True:
            m = self._FIM_FRASE.search(self.buffer)
            if not m:
                break
            frase = self.buffer[: m.end()].strip()
            self.buffer = self.buffer[m.end() :]
            self.pendente = f"{self.pendente} {frase}".strip()
            if len(self.pendente) >= MIN_CHARS_FRASE:
                prontas.extend(_dividir_se_longa(self.pendente))
                self.pendente = ""
        return prontas

    def finalizar(self):
        resto = f"{self.pendente} {self.buffer}".strip()
        self.buffer = ""
        self.pendente = ""
        return _dividir_se_longa(resto) if resto else []


def _aplicar_threads_torch():
    if THREADS_TORCH:
        torch.set_num_threads(int(THREADS_TORCH))


class MotorDeVoz:
    def __init__(self, dispositivo):
        _aplicar_threads_torch()
        self.estatisticas = []
        with silencio():
            tts = TTS(MODELO_TTS).to(dispositivo)
            self.modelo = tts.synthesizer.tts_model
            self._tts = tts

            cfg = self.modelo.config
            self.latentes_por_emocao = {}
            cache_arquivos = {}

            for emocao, dados in PERFIS_EMOCAO.items():
                arq = (
                    dados["arquivo"]
                    if os.path.exists(dados["arquivo"])
                    else ARQUIVO_VOZ_REF
                )
                if arq not in cache_arquivos:
                    cache_arquivos[arq] = self.modelo.get_conditioning_latents(
                        audio_path=[arq],
                        gpt_cond_len=getattr(cfg, "gpt_cond_len", 30),
                        gpt_cond_chunk_len=getattr(cfg, "gpt_cond_chunk_len", 4),
                        max_ref_length=getattr(cfg, "max_ref_len", 30),
                        sound_norm_refs=getattr(cfg, "sound_norm_refs", False),
                    )
                self.latentes_por_emocao[emocao] = cache_arquivos[arq]

            self.taxa = TAXA_AUDIO
            self._sintetizar("Oi, tudo bem?", "NORMAL")

        self.t_primeiro_som = None
        self.fila_frases = queue.Queue()
        self.fila_audio = queue.Queue()
        self._thread_tts = threading.Thread(
            target=self._loop_tts, name="ron-tts", daemon=True
        )
        self._thread_player = threading.Thread(
            target=self._loop_player, name="ron-player", daemon=True
        )
        self._thread_tts.start()
        self._thread_player.start()

    def _sintetizar(self, texto, emocao="NORMAL"):
        if USAR_VOZ_RAPIDA:
            perfil = PERFIS_EDGE.get(emocao, PERFIS_EDGE["NORMAL"])
            arq_temp = "fala_temp_edge.mp3"

            async def _gerar_edge():
                comunicador = edge_tts.Communicate(
                    texto, VOZ_EDGE, rate=perfil["rate"], pitch=perfil["pitch"]
                )
                await comunicador.save(arq_temp)

            asyncio.run(_gerar_edge())
            # Lê o arquivo MP3 gerado como array float32 na taxa esperada pelo player
            import librosa

            wav, _ = librosa.load(arq_temp, sr=self.taxa, mono=True)
            return wav.astype(np.float32)

        perfil = PERFIS_EMOCAO.get(emocao, PERFIS_EMOCAO["NORMAL"])
        gpt_cond_latent, speaker_embedding = self.latentes_por_emocao[emocao]

        with torch.inference_mode():
            saida = self.modelo.inference(
                text=texto,
                language="pt",
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                enable_text_splitting=False,
                temperature=perfil["temperature"],
                speed=perfil["speed"],
                **PARAMS_XTTS_BASE,
            )
        wav = saida["wav"]
        if torch.is_tensor(wav):
            wav = wav.detach().cpu().numpy()
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)

        ativos = np.flatnonzero(np.abs(wav) > LIMIAR_SILENCIO)
        if ativos.size:
            ini = max(0, ativos[0] - int(self.taxa * 0.04))
            fim = min(len(wav), ativos[-1] + int(self.taxa * 0.10))
            wav = wav[ini:fim]

        pausa = PAUSA_RETICENCIAS if texto.endswith("...") else PAUSA_NORMAL
        return np.concatenate([wav, np.zeros(int(self.taxa * pausa), dtype=np.float32)])

    def _loop_tts(self):
        _aplicar_threads_torch()
        while True:
            item = self.fila_frases.get()
            try:
                if item is None:
                    self.fila_audio.put(None)
                    return
                frase, emocao = item
                t0 = time.perf_counter()
                wav = self._sintetizar(frase, emocao)
                self.estatisticas.append(
                    (len(frase), len(wav) / self.taxa, time.perf_counter() - t0)
                )
                if getattr(self, "cancelado", False):
                    continue
                self.fila_audio.put(wav)
            except Exception as e:
                print(f"\n[Erro ao gerar voz neural: {e}]")
            finally:
                self.fila_frases.task_done()

    def _loop_player(self):
        while True:
            audio = self.fila_audio.get()
            try:
                if audio is None:
                    return
                if not getattr(self, "cancelado", False):
                    if self.t_primeiro_som is None:
                        self.t_primeiro_som = time.perf_counter()
                    sd.play(audio, samplerate=self.taxa)
                    sd.wait()
            except Exception:
                pass
            finally:
                self.fila_audio.task_done()

    def falar(self, frase, emocao="NORMAL"):
        texto = preparar_texto_voz(frase)
        if texto:
            self.fila_frases.put((texto, emocao))

    def aguardar(self):
        self.fila_frases.join()
        self.fila_audio.join()

    def interromper(self):
        self.cancelado = True
        while not self.fila_frases.empty():
            try:
                self.fila_frases.get_nowait()
                self.fila_frases.task_done()
            except Exception:
                break
        while not self.fila_audio.empty():
            try:
                self.fila_audio.get_nowait()
                self.fila_audio.task_done()
            except Exception:
                break
        try:
            sd.stop()
        except Exception:
            pass

    def encerrar(self):
        self.fila_frases.put(None)
        self._thread_tts.join(timeout=60)
        self._thread_player.join(timeout=60)


def carregar_memorias():
    estrutura_padrao = {"fatos_permanentes": [], "diario": []}
    if not os.path.exists(ARQUIVO_MEMORIA):
        return estrutura_padrao
    try:
        with open(ARQUIVO_MEMORIA, "r", encoding="utf-8") as f:
            dados = json.load(f)
        if isinstance(dados, list):
            return {"fatos_permanentes": [], "diario": dados}
        if isinstance(dados, dict):
            dados.setdefault("fatos_permanentes", [])
            dados.setdefault("diario", [])
            return dados
        raise ValueError("formato inesperado")
    except Exception as e:
        backup = (
            f"{ARQUIVO_MEMORIA}.corrompido-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
        try:
            os.replace(ARQUIVO_MEMORIA, backup)
            print(f"[Aviso: memória ilegível ({e}). Cópia guardada em '{backup}'.]")
        except OSError:
            print(f"[Aviso: memória ilegível ({e}).]")
        return estrutura_padrao


def _gravar_memorias(memorias):
    temporario = ARQUIVO_MEMORIA + ".tmp"
    with open(temporario, "w", encoding="utf-8") as f:
        json.dump(memorias, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporario, ARQUIVO_MEMORIA)


def salvar_novas_memorias(historico_conversa, memorias_antigas):
    print("\n[RON-35 está organizando o que aprendeu hoje na memória...]")
    linhas = []
    for m in historico_conversa:
        if m["role"] == "system":
            continue
        quem = "Pessoa" if m["role"] == "user" else "RON-35"
        linhas.append(f"{quem}: {m['content']}")
    texto_conversa = "\n".join(linhas)[-6000:]

    fatos_atuais = (
        "\n".join(memorias_antigas.get("fatos_permanentes", [])) or "Nenhum ainda."
    )

    prompt_resumo = f"""
    Analise a conversa abaixo entre as pessoas e você (RON-35).
    Classifique o que houve de novo em duas categorias separadas:

    1. FATOS_PERMANENTES: Apenas descobertas definitivas sobre o Gui, pessoas próximas, gostos fixos ou decisões sobre o corpo do robô que você deve lembrar para sempre (que ainda não estejam na lista atual). Se não houver nenhum fato definitivo novo, escreva NENHUM.
    2. DIARIO: Um resumo curto (1 ou 2 frases) do que aconteceu ou foi conversado hoje. Se não houver nada relevante, escreva NADA_NOVO.

    Fatos permanentes já salvos:
    {fatos_atuais}

    Responda EXATAMENTE neste formato:
    FATOS_PERMANENTES: <lista separada por ponto e vírgula, ou NENHUM>
    DIARIO: <resumo do dia, ou NADA_NOVO>

    Conversa:
    {texto_conversa}
    """
    try:
        resposta = ollama.chat(
            model=MODELO_LLM,
            messages=[{"role": "user", "content": prompt_resumo}],
            think=False,
            options={"num_predict": 200, "num_ctx": 4096},
        )
        texto_resp = limpar_emojis(resposta["message"]["content"]).strip()
    except Exception as e:
        print(f"[Não consegui resumir a conversa agora: {e}]")
        return

    mudou = False
    for linha in texto_resp.splitlines():
        linha = linha.strip()
        if linha.upper().startswith("FATOS_PERMANENTES:"):
            conteudo = linha.split(":", 1)[1].strip()
            if conteudo and "NENHUM" not in conteudo.upper():
                for fato in conteudo.split(";"):
                    fato_limpo = fato.strip(" .-")
                    if (
                        len(fato_limpo) > 4
                        and fato_limpo not in memorias_antigas["fatos_permanentes"]
                    ):
                        memorias_antigas["fatos_permanentes"].append(fato_limpo)
                        mudou = True
                        print(f"[Novo fato permanente aprendido!]: {fato_limpo}")

        elif linha.upper().startswith("DIARIO:"):
            conteudo = linha.split(":", 1)[1].strip()
            if conteudo and "NADA_NOVO" not in conteudo.upper() and len(conteudo) > 5:
                data_hoje = datetime.now().strftime("%d/%m/%Y %H:%M")
                memorias_antigas["diario"].append(f"[{data_hoje}] {conteudo}")
                mudou = True
                print(f"[Novo registro no diário!]: {conteudo}")

    if mudou:
        try:
            _gravar_memorias(memorias_antigas)
        except Exception as e:
            print(f"[Erro ao gravar a memória: {e}]")
    else:
        print("[Nenhuma memória nova relevante para salvar hoje.]")


def buscar_na_internet(pergunta):
    texto_min = pergunta.lower()
    # Nunca pesquisa na internet se for pergunta pessoal sobre o Gui ou memórias
    if any(
        p in texto_min.split()
        for p in [
            "eu",
            "meu",
            "minha",
            "meus",
            "minhas",
            "gui",
            "lembra",
            "memória",
            "memoria",
        ]
    ):
        return ""
    if any(p in texto_min for p in ["que horas", "que dia", "data de hoje"]):
        return ""

    gatilhos = [
        "pesquise",
        "pesquisa",
        "busca",
        "busque",
        "internet",
        "google",
        "notícia",
        "noticias",
        "hoje",
        "agora",
        "clima",
        "tempo",
        "previsão",
        "chover",
        "temperatura",
        "placar",
        "jogo",
        "ganhou",
        "preço",
        "quanto custa",
        "lançamento",
        "novidade",
        "atualmente",
        "fortuna",
        "patrimonio",
        "patrimônio",
        "bilhões",
        "bilhoes",
        "milhões",
        "vale",
    ]
    if not any(g in texto_min for g in gatilhos):
        return ""

    try:
        print("[RON-35 está pesquisando na internet...]")
        ano_atual = datetime.now().year
        if any(w in texto_min for w in ["clima", "tempo", "chover", "temperatura"]):
            consulta = f"previsao do tempo {pergunta} hoje"
        elif any(w in texto_min for w in ["atualmente", "hoje", "agora", "atual"]):
            consulta = f"{pergunta} {ano_atual}"
        else:
            consulta = pergunta

        resultados = list(
            DDGS().text(consulta, region="br-pt", timelimit="y", max_results=3)
        )
        if not resultados:
            return "\n\n[AVISO DO SISTEMA: A busca na internet não retornou dados agora. Diga ao Gui de forma engraçada que a conexão falhou.]"

        resumo = "\n".join(
            f"- {r.get('title', '')}: {r.get('body', '')}" for r in resultados
        )
        return (
            f"\n\n[DADOS REAIS DA INTERNET AGORA:\n{resumo}\n"
            "INSTRUÇÃO OBRIGATÓRIA: Responda à pergunta do Gui usando esses fatos e números reais acima, mantendo seu jeito zoeiro e curto!]"
        )
    except Exception:
        return ""

        if not resultados:
            return "\n\n[AVISO DO SISTEMA: A busca na internet não retornou dados agora. Diga ao Gui de forma engraçada que a conexão falhou.]"

        resumo = "\n".join(
            f"- {r.get('title', '')}: {r.get('body', '')}" for r in resultados
        )
        return (
            f"\n\n[DADOS REAIS DA INTERNET AGORA:\n{resumo}\n"
            "INSTRUÇÃO OBRIGATÓRIA: Responda à pergunta do Gui usando esses fatos e números reais acima, mantendo seu jeito zoeiro e curto!]"
        )
    except Exception:
        return ""

    try:
        print("[RON-35 está pesquisando na internet...]")
        # Melhora a busca se for sobre clima
        consulta = (
            f"previsao do tempo {pergunta} hoje"
            if any(w in texto_min for w in ["clima", "tempo", "chover", "temperatura"])
            else pergunta
        )
        resultados = list(DDGS().text(consulta, region="br-pt", max_results=3))
        if not resultados:
            return "\n\n[AVISO DO SISTEMA: A busca na internet não retornou dados agora. Diga ao Gui de forma engraçada que a conexão falhou e você não conseguiu ver os dados.]"

        resumo = "\n".join(
            f"- {r.get('title', '')}: {r.get('body', '')}" for r in resultados
        )
        return (
            f"\n\n[DADOS REAIS DA INTERNET AGORA:\n{resumo}\n"
            "INSTRUÇÃO OBRIGATÓRIA: Responda à pergunta do Gui usando esses fatos e números reais acima, mantendo seu jeito zoeiro e curto!]"
        )
    except Exception:
        return ""


def gerar_stream_cascata(mensagens):
    for provedor in CASCATA_NUVEM:
        try:
            cliente = provedor.get("cliente") or OpenAI(
                api_key=provedor["chave"],
                base_url=provedor["url"],
            )
            resposta = cliente.chat.completions.create(
                model=provedor["modelo"],
                messages=mensagens,
                stream=True,
                max_tokens=400,
                temperature=0.55,
            )
            for chunk in resposta:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
            return

        except Exception as e:
            print(f"[GROQ ERRO] {provedor['nome']}: {e}")
            continue

    # Último nível da cascata: Ollama 100% offline no seu PC
    stream_local = ollama.chat(
        model=MODELO_LLM,
        messages=mensagens,
        stream=True,
        think=False,
        keep_alive="30m",
        options=OPCOES_LLM,
    )
    for pedaco in stream_local:
        yield pedaco["message"]["content"]


def tocar_som_boot():
    try:
        taxa = 24000
        # Sequência de 4 notas futuristas subindo de tom (Mi5 -> Sol#5 -> Si5 -> Mi6)
        notas = [(659.25, 0.11), (830.61, 0.11), (987.77, 0.13), (1318.51, 0.30)]
        partes = []
        for freq, dur in notas:
            t = np.linspace(0, dur, int(taxa * dur), endpoint=False)
            # Mistura onda limpa com harmônico leve para soar como robô simpático
            onda = 0.22 * np.sin(2 * np.pi * freq * t) + 0.08 * np.sin(
                4 * np.pi * freq * t
            )
            # Suaviza início e fim de cada bipe para não dar estalo
            fade = int(taxa * 0.015)
            onda[:fade] *= np.linspace(0, 1, fade)
            onda[-fade:] *= np.linspace(1, 0, fade)
            partes.append(onda)
            partes.append(np.zeros(int(taxa * 0.025)))  # Pequena pausa entre os bipes
        som = np.concatenate(partes).astype(np.float32)
        sd.play(som, samplerate=taxa)
        sd.wait()
    except Exception:
        pass


def tocar_efeito_emocao(tipo="FELIZ"):
    """Sintetiza efeitos sonoros expressivos de robô em tempo real (zero arquivos externos)."""

    def _executar():
        try:
            taxa = 24000
            partes = []

            if tipo == "FELIZ":
                # Trinado alegre ascendente com vibrato estilo Wall-E
                notas = [(780, 1040, 0.08), (1040, 1480, 0.12)]
                for f1, f2, dur in notas:
                    t = np.linspace(0, dur, int(taxa * dur), endpoint=False)
                    freq = np.linspace(f1, f2, len(t)) + 35 * np.sin(2 * np.pi * 28 * t)
                    fase = 2 * np.pi * np.cumsum(freq) / taxa
                    onda = 0.22 * np.sin(fase) + 0.06 * np.sin(2 * fase)
                    fade = int(taxa * 0.012)
                    onda[:fade] *= np.linspace(0, 1, fade)
                    onda[-fade:] *= np.linspace(1, 0, fade)
                    partes.append(onda)
                    partes.append(np.zeros(int(taxa * 0.02)))

            elif tipo == "TRISTE":
                # Deslize grave descendente de desânimo
                dur = 0.32
                t = np.linspace(0, dur, int(taxa * dur), endpoint=False)
                freq = np.linspace(620, 290, len(t))
                fase = 2 * np.pi * np.cumsum(freq) / taxa
                onda = 0.22 * np.sin(fase)
                fade = int(taxa * 0.025)
                onda[:fade] *= np.linspace(0, 1, fade)
                onda[-fade:] *= np.linspace(1, 0, fade)
                partes.append(onda)

            elif tipo == "BRAVO":
                # Zumbido duplo grave de protesto
                for f in (220, 175):
                    dur = 0.11
                    t = np.linspace(0, dur, int(taxa * dur), endpoint=False)
                    onda = (
                        0.22
                        * np.sign(np.sin(2 * np.pi * f * t))
                        * np.sin(2 * np.pi * (f * 2) * t)
                    )
                    fade = int(taxa * 0.01)
                    onda[:fade] *= np.linspace(0, 1, fade)
                    onda[-fade:] *= np.linspace(1, 0, fade)
                    partes.append(onda)
                    partes.append(np.zeros(int(taxa * 0.025)))

            elif tipo == "PENSANDO":
                # Bipes suaves de curiosidade enquanto processa
                for f in (640, 860, 740):
                    dur = 0.055
                    t = np.linspace(0, dur, int(taxa * dur), endpoint=False)
                    onda = 0.15 * np.sin(2 * np.pi * f * t)
                    fade = int(taxa * 0.008)
                    onda[:fade] *= np.linspace(0, 1, fade)
                    onda[-fade:] *= np.linspace(1, 0, fade)
                    partes.append(onda)
                    partes.append(np.zeros(int(taxa * 0.03)))

            if partes:
                som = np.concatenate(partes).astype(np.float32)
                sd.play(som, samplerate=taxa)
                sd.wait()
        except Exception:
            pass

    threading.Thread(target=_executar, daemon=True).start()


def iniciar_ron():
    global PERSONALIDADE_BASE, buscar_na_internet, gerar_stream_cascata
    if not os.path.exists(ARQUIVO_VOZ_REF) and not USAR_VOZ_RAPIDA:
        raise FileNotFoundError(
            f"Coloque o arquivo '{ARQUIVO_VOZ_REF}' dentro da pasta RON35!"
        )

    memorias = carregar_memorias()
    bloco_memorias = ""
    if memorias["fatos_permanentes"]:
        fatos = "\n".join(f"- {f}" for f in memorias["fatos_permanentes"])
        bloco_memorias += (
            f"\n\nFatos permanentes que você sabe sobre o Gui e o mundo:\n{fatos}"
        )
    if memorias["diario"]:
        ultimas_diario = "\n".join(memorias["diario"][-8:])
        bloco_memorias += f"\n\nSuas lembranças recentes (Diário):\n{ultimas_diario}"

    dias_semana = [
        "segunda-feira",
        "terça-feira",
        "quarta-feira",
        "quinta-feira",
        "sexta-feira",
        "sábado",
        "domingo",
    ]
    historico = [{"role": "system", "content": PERSONALIDADE_BASE + bloco_memorias}]
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    voz = MotorDeVoz(dispositivo)

    tag_pattern = re.compile(
        r"^\[[\.\s]*(NORMAL|FELIZ|TRISTE|BRAVO)[\.\s]*\]\s*", re.IGNORECASE
    )

    ouvidos_ativos = True

    lock_conversa = threading.Lock()

    def interromper_tudo():
        voz.interromper()
        visor.definir("PARADO", "NORMAL")
        visor.escrever_chat("SISTEMA", "[RON-35 interrompido por você!]")

    def processar_mensagem(fala):
        global \
            OPCOES_LLM, \
            PERSONALIDADE_BASE, \
            buscar_na_internet, \
            gerar_stream_cascata, \
            capturar_e_descrever, \
            cadastrar_rosto, \
            identificar_quem_esta_na_camera
        nonlocal bloco_memorias
        with lock_conversa:
            fala = fala.strip()
            if not fala:
                return

            if fala.lower() in ["/r", "/recarregar"]:
                global OPCOES_LLM
                try:
                    ns = {}
                    with open(__file__, "r", encoding="utf-8") as f:
                        codigo_novo = f.read().rsplit("if __name__", 1)[0]
                    exec(codigo_novo, ns)

                    PERSONALIDADE_BASE = ns["PERSONALIDADE_BASE"]
                    OPCOES_LLM = ns["OPCOES_LLM"]
                    buscar_na_internet = ns["buscar_na_internet"]
                    gerar_stream_cascata = ns["gerar_stream_cascata"]
                    import ron_olhos

                    importlib.reload(ron_olhos)
                    capturar_e_descrever = ron_olhos.capturar_e_descrever
                    cadastrar_rosto = ron_olhos.cadastrar_rosto
                    identificar_quem_esta_na_camera = (
                        ron_olhos.identificar_quem_esta_na_camera
                    )
                    visor.escrever_chat(
                        "SISTEMA",
                        "\n[SISTEMA: Código, OPCOES_LLM, olhos e personalidade recarregados em 0.1s!]",
                    )
                except Exception as e:
                    visor.escrever_chat("SISTEMA", f"\n[ERRO NO /R: {e}]")
                return

            if fala.lower() in ["/v", "/visor"]:
                visor.root.after(0, visor.recarregar_layout)

                return

            if fala.lower().startswith("/rosto"):
                nome = fala[6:].strip() or "Gui"
                visor.escrever_chat(
                    "SISTEMA",
                    f"\n[VISÃO: Olhe para a câmera! Capturando rosto de '{nome}'...]",
                )
                res = cadastrar_rosto(nome)
                visor.escrever_chat("SISTEMA", f"\n{res}")
                return

            if any(
                p in fala.lower()
                for p in [
                    "/lanterna",
                    "/luz",
                    "liga a lanterna",
                    "ligar a lanterna",
                    "apaga a lanterna",
                    "desliga a lanterna",
                ]
            ):
                from ron_olhos import alternar_lanterna

                visor.escrever_chat("SISTEMA", f"\n{alternar_lanterna()}")
                return

            if fala.lower() in ["/mic", "/ouvir", "/microfone"]:
                nonlocal ouvidos_ativos
                ouvidos_ativos = not ouvidos_ativos
                status = (
                    "LIGADOS (pode falar comigo!)" if ouvidos_ativos else "DESLIGADOS"
                )
                visor.escrever_chat("SISTEMA", f"\n[OUVIDOS: {status}]")
                return

            if fala == "+":
                if len(historico) >= 3 and historico[-1]["role"] == "assistant":
                    salvar_exemplo_treino(
                        historico[-2]["content"], historico[-1]["content"]
                    )
                    total = sum(1 for _ in open(ARQUIVO_DATASET, encoding="utf-8"))
                    visor.escrever_chat(
                        "SISTEMA",
                        f"[TREINO: Resposta salva no dataset! Total acumulado: {total} exemplos]",
                    )
                else:
                    visor.escrever_chat(
                        "SISTEMA", "[TREINO: Nenhuma resposta recente para salvar.]"
                    )
                return

            if fala == "-":
                if len(historico) >= 3 and historico[-1]["role"] == "assistant":
                    historico.pop()
                    historico.pop()
                    visor.escrever_chat(
                        "SISTEMA",
                        "[TREINO: Última resposta descartada do contexto.]",
                    )
                else:
                    visor.escrever_chat("SISTEMA", "[TREINO: Nada para descartar.]")
                return

            if fala.lower().startswith("/lembrar "):
                novo_fato = fala[9:].strip()
                if novo_fato:
                    if novo_fato not in memorias["fatos_permanentes"]:
                        memorias["fatos_permanentes"].append(novo_fato)
                        _gravar_memorias(memorias)
                        salvar_memoria_associativa(novo_fato, pessoa="Gui")
                    bloco_memorias += f"\n- {novo_fato}"
                    visor.escrever_chat(
                        "SISTEMA", f"[MEMÓRIA FIXA ADICIONADA]: {novo_fato}"
                    )
                return

            if fala.lower() in ["sair", "tchau", "desligar"]:
                despedida = "Até logo! Vou guardar tudo o que conversamos hoje nos meus circuitos."
                visor.definir("FALANDO", "NORMAL")
                visor.escrever_chat("RON", despedida)
                voz.falar(despedida, "NORMAL")
                voz.aguardar()
                visor.definir("PARADO", "NORMAL")
                return

            historico.append({"role": "user", "content": fala})
            visor.definir("PENSANDO")
            tocar_efeito_emocao("PENSANDO")
            voz.cancelado = False

            try:
                if any(
                    g in fala.lower()
                    for g in [
                        "pesquise",
                        "pesquisa",
                        "busca",
                        "internet",
                        "clima",
                        "tempo",
                        "atualmente",
                        "notícia",
                        "hoje",
                    ]
                ):
                    visor.definir("PESQUISANDO")

                info_web = buscar_na_internet(fala)
                info_visao = ""
                gatilhos_visao = [
                    "o que você vê",
                    "o que voce ve",
                    "o que vc vê",
                    "o que vc ve",
                    "oq você vê",
                    "oq voce ve",
                    "oq vc vê",
                    "oq vc ve",
                    "tá vendo",
                    "ta vendo",
                    "esta vendo",
                    "está vendo",
                    "olhe",
                    "olha",
                    "na minha mão",
                    "na minha mao",
                    "quem sou eu",
                    "me reconhece",
                    "estou usando",
                    "me vendo",
                    "enxergando",
                    "câmera",
                    "frente",
                    "segurando",
                    "isso aqui",
                    "esse objeto",
                    "novo objeto",
                    "meu lado",
                    "tente de novo",
                    "olha de novo",
                    "agora",
                    "quem sou",
                    "quem é",
                    "pareço",
                    "roupa",
                    "camisa",
                    "cor",
                    "luz",
                ]

                fala_low = fala.lower()
                resultado_criacao = ""
                acao_criativa, descricao_contextual = decidir_intencao_contextual(
                    fala, historico[1:], cliente_groq
                )

                if acao_criativa == "MODELO_3D":
                    visor.definir("PESQUISANDO")
                    visor.iniciar_holograma_geracao("GERANDO PEÇA 3D (.STL)")
                    try:
                        resultado_criacao = "\n\n" + str(
                            gerar_modelo_3d_ron(
                                descricao_contextual,
                                cliente_groq,
                                visor.mostrar_imagem_chat,
                            )
                            or ""
                        )
                    finally:
                        visor.parar_holograma_geracao()

                elif acao_criativa == "IMAGEM":
                    visor.definir("PESQUISANDO")
                    visor.iniciar_holograma_geracao("MATERIALIZANDO IMAGEM")
                    try:
                        resultado_criacao = "\n\n" + gerar_imagem_ron(
                            descricao_contextual,
                            cliente_groq,
                            CHAVE_GEMINI,
                            visor.mostrar_imagem_chat,
                            visor.motor_imagem.get(),
                        )
                    finally:
                        visor.parar_holograma_geracao()

                elif acao_criativa == "TEXTO":
                    visor.definir("PESQUISANDO")
                    resultado_criacao = "\n\n" + escrever_texto_ron(
                        descricao_contextual, cliente_groq
                    )

                # Só aciona a câmera se NÃO for um pedido de criação
                if not resultado_criacao and any(g in fala_low for g in gatilhos_visao):
                    visor.definir("PESQUISANDO")
                    info_visao = (
                        capturar_e_descrever(fala)
                        or "[VISÃO: Não consegui capturar a imagem agora.]"
                    )
                    info_visao += "\n[INSTRUÇÃO: Descreva apenas o que você realmente vê na câmera agora. Se reconheceu alguém cadastrado, chame pelo nome reconhecido. Nunca invente histórias ou novelas.]"
                _, nome_cam = identificar_quem_esta_na_camera()
                pessoa_atual = (
                    nome_cam if (nome_cam and nome_cam != "Desconhecido") else "Gui"
                )

                bloco_memorias = "\n\n" + buscar_memorias_conectadas(
                    fala, pessoa=pessoa_atual
                )

                agora = datetime.now()
                hora_atual = f"\n\n[HORÁRIO EXATO AGORA: {dias_semana[agora.weekday()]}, {agora.strftime('%d/%m/%Y')}, às {agora.strftime('%H:%M')}.]"
                mensagens_envio = [
                    {
                        "role": "system",
                        "content": PERSONALIDADE_BASE
                        + hora_atual
                        + bloco_memorias
                        + resultado_criacao,
                    }
                ] + historico[1:][-23:]

                data_hora_str = f"[Data e hora reais agora: {dias_semana[agora.weekday()]}, {agora.strftime('%d/%m/%Y')} às {agora.strftime('%H:%M')}]"
                texto_para_ia = (
                    f"{data_hora_str}\n{fala}"
                    + (f"\n\n{info_visao}" if info_visao else "")
                    + (f"\n\n{info_web}" if info_web else "")
                    + "\n[Lembrete: Responda em no máximo 2 frases curtas, naturais e diretas, sem inventar assuntos externos.]"
                )
                mensagens_envio[-1] = {"role": "user", "content": texto_para_ia}

                stream = gerar_stream_cascata(mensagens_envio)
                segmentador = SegmentadorDeFrases()
                resposta_completa = ""
                buffer_inicio = ""
                emocao_atual = "NORMAL"
                tag_resolvida = False
                frases_retidas = []
                falando_iniciado = False

                for pedaco in stream:
                    if getattr(voz, "cancelado", False):
                        break

                    texto = limpar_emojis(pedaco).replace("\n", " ")
                    if tag_resolvida:
                        texto = re.sub(
                            r"\[(NORMAL|FELIZ|TRISTE|BRAVO)\]",
                            "",
                            texto,
                            flags=re.IGNORECASE,
                        )
                    texto = re.sub(
                        r"^(NORMAL|FELIZ|TRISTE|BRAVO)\s*[-:]\s*",
                        "",
                        texto,
                        flags=re.IGNORECASE,
                    )

                    if not texto:
                        continue

                    if not tag_resolvida:
                        buffer_inicio += texto
                        if "]" in buffer_inicio or len(buffer_inicio) >= 12:
                            m = tag_pattern.match(buffer_inicio.lstrip())
                            if m:
                                emocao_atual = m.group(1).upper()
                                texto = buffer_inicio.lstrip()[m.end() :]
                            else:
                                texto = buffer_inicio
                            tag_resolvida = True
                            visor.definir("FALANDO", emocao_atual)
                            if emocao_atual in ["FELIZ", "TRISTE", "BRAVO"]:
                                tocar_efeito_emocao(emocao_atual)

                            visor.escrever_chat("RON", "")
                        else:
                            continue

                    if not texto:
                        continue

                    visor.anexar_stream(texto)
                    resposta_completa += texto

                    for frase in segmentador.alimentar(texto):
                        if FALAR_DURANTE_GERACAO:
                            voz.falar(frase, emocao_atual)
                        else:
                            frases_retidas.append(frase)

                if not tag_resolvida and buffer_inicio:
                    resposta_completa = buffer_inicio
                    visor.definir("FALANDO", emocao_atual)
                    visor.escrever_chat("RON", resposta_completa)

                for frase in segmentador.finalizar():
                    if FALAR_DURANTE_GERACAO:
                        voz.falar(frase, emocao_atual)
                    else:
                        frases_retidas.append(frase)

                if frases_retidas and not getattr(voz, "cancelado", False):
                    for trecho in agrupar_frases(frases_retidas):
                        voz.falar(trecho, emocao_atual)

                if not getattr(voz, "cancelado", False):
                    voz.aguardar()
                visor.definir("PARADO", emocao_atual)

                if resposta_completa.strip():
                    historico.append(
                        {
                            "role": "assistant",
                            "content": f"[{emocao_atual}] {resposta_completa.strip()}",
                        }
                    )

                    # Extrai e salva fatos relevantes no perfil exclusivo de pessoa_atual
                    def _aprender_sobre_pessoa(fala_u, resp_r, dono_mem):
                        try:
                            if not CHAVE_GROQ or len(fala_u.split()) < 4:
                                return
                            prompt_ext = (
                                f"Analise a frase de {dono_mem}: '{fala_u}'. "
                                f"Se contiver um fato pessoal, gosto, plano ou informação importante para lembrar sobre {dono_mem} no futuro, "
                                f"resuma em UMA frase curta na 3ª pessoa (ex: '{dono_mem} gosta de...'). "
                                f"Se for apenas cumprimento, pergunta comum ou conversa passageira, responda exatamente NADA."
                            )
                            r = cliente_groq.chat.completions.create(
                                model="qwen/qwen3.8-27b",
                                messages=[{"role": "user", "content": prompt_ext}],
                                max_tokens=60,
                                temperature=0.1,
                            )
                            fato = r.choices[0].message.content.strip()
                            if fato and "NADA" not in fato.upper() and len(fato) > 6:
                                salvar_memoria_associativa(fato, pessoa=dono_mem)
                        except Exception:
                            pass

                    threading.Thread(
                        target=_aprender_sobre_pessoa,
                        args=(fala, resposta_completa.strip(), pessoa_atual),
                        daemon=True,
                    ).start()

                else:
                    historico.pop()

            except Exception as e:
                visor.definir("PARADO", "NORMAL")
                visor.escrever_chat("SISTEMA", f"[Erro ao gerar resposta: {e}]")
                if historico and historico[-1]["role"] == "user":
                    historico.pop()

    visor = VisorRON35(
        on_enviar_mensagem=processar_mensagem, on_interromper=interromper_tudo
    )

    def iniciar_servicos():
        tocar_som_boot()
        visor.escrever_chat(
            "SISTEMA",
            "Circuitos do RON-35 online! Digite ao lado (ele vai fuxicar enquanto você escreve) ou aperte ESC para interromper.",
        )

    threading.Thread(target=iniciar_servicos, daemon=True).start()

    def loop_vigilante_presenca():
        estava_ausente = False
        segundos_sem_ninguem = 0
        ultimo_cumprimento = 0.0

        while True:
            time.sleep(3)
            if (
                visor.estado != "PARADO"
                or visor.fuxicando
                or (time.time() - ultimo_cumprimento) < 120
            ):
                continue

            tem_rosto, nome = identificar_quem_esta_na_camera()
            if tem_rosto is None:
                continue

            if not tem_rosto:
                segundos_sem_ninguem += 3
                if segundos_sem_ninguem >= 300 and not estava_ausente:
                    estava_ausente = True
                    print("[VIGILANTE] Você saiu da câmera — aguardando você voltar...")
            else:
                if estava_ausente and nome and nome != "Desconhecido":
                    estava_ausente = False
                    segundos_sem_ninguem = 0
                    ultimo_cumprimento = time.time()
                    print(
                        f"[VIGILANTE] {nome} chegou! Olhando o ambiente e puxando assunto..."
                    )

                    visao_atual = capturar_e_descrever(
                        "O que o Gui está fazendo ou segurando ao chegar?"
                    )
                    gatilho_chegada = (
                        f"{visao_atual}\n"
                        f"[EVENTO DA CÂMERA: Você acabou de ver {nome} chegar na sua frente! "
                        f"Tome iniciativa, fique feliz, comente naturalmente o que viu se fizer sentido e puxe assunto de forma curta.]"
                    )
                    threading.Thread(
                        target=processar_mensagem, args=(gatilho_chegada,), daemon=True
                    ).start()
                segundos_sem_ninguem = 0

    threading.Thread(target=loop_vigilante_presenca, daemon=True).start()

    def tocar_bipe_ouvindo():
        try:
            taxa = 44100
            # Dois bipes curtinhos e suaves subindo de tom (Lá5 -> Dó#6)
            notas = [(880.0, 0.08), (1108.73, 0.11)]
            partes = []
            for freq, dur in notas:
                t = np.linspace(0, dur, int(taxa * dur), endpoint=False)
                onda = 0.25 * np.sin(2 * np.pi * freq * t)
                fade = int(taxa * 0.01)
                onda[:fade] *= np.linspace(0, 1, fade)
                onda[-fade:] *= np.linspace(1, 0, fade)
                partes.append(onda)
                partes.append(np.zeros(int(taxa * 0.02)))
            sd.play(np.concatenate(partes).astype(np.float32), samplerate=taxa)
            sd.wait()
        except Exception as e:
            print(f"[ERRO BIPE]: {e}")

    def loop_ouvidos():
        variacoes_nome = [
            "ron",
            "rôm",
            "rom",
            "roni",
            "rony",
            "ronie",
            "hom",
            "run",
            "ram",
            "rol",
            "rao",
            "rão",
        ]

        saudacoes_chamada = ["ei", "e aí", "eai", "oi", "fala", "olá", "ola", "hey"]
        escuta_ativa_ate = 0.0

        while True:
            if not ouvidos_ativos or visor.estado != "PARADO":
                time.sleep(0.3)
                continue
            try:
                texto_ouvido = ouvir_uma_frase(timeout_inicio=5.0, max_duracao=15.0)
                if not texto_ouvido or not ouvidos_ativos:
                    continue

                texto_limpo = re.sub(
                    r"[^\w\sáéíóúâêîôûãõàç]", "", texto_ouvido.lower()
                ).strip()
                palavras = texto_limpo.split()
                agora = time.time()

                # Verifica se alguma palavra da frase é "ron" (ou variação fonética)
                chamou = any(p in variacoes_nome for p in palavras)
                if getattr(ron_ouvidos, "escuta_forcada", False):
                    chamou = True
                    ron_ouvidos.escuta_forcada = False
                if not chamou and agora > escuta_ativa_ate:
                    continue

                # Se você falou APENAS "Ei RON" / "RON", toca o bipe duplo e fica ouvindo sua pergunta por 12s!
                so_chamou = all(
                    p in (variacoes_nome + saudacoes_chamada) for p in palavras
                )
                if so_chamou and len(palavras) <= 3:
                    escuta_ativa_ate = time.time() + 12.0
                    visor.escrever_chat(
                        "SISTEMA", "\n[OUVIDOS: Tô ouvindo, pode falar!]"
                    )
                    tocar_bipe_ouvindo()
                    continue

                # Mantém a janela aberta por 15s após responder para você continuar o papo sem repetir o nome
                escuta_ativa_ate = time.time() + 15.0
                print(f"[OUVIDOS] Você disse: {texto_ouvido}")
                visor.escrever_chat("VOCE", texto_ouvido)
                processar_mensagem(texto_ouvido)
            except Exception as e:
                print(f"[ERRO OUVIDOS]: {e}")
                time.sleep(1)

    threading.Thread(target=loop_ouvidos, daemon=True).start()

    try:
        visor.iniciar_loop()
    finally:
        if len(historico) > 1:
            salvar_novas_memorias(historico, memorias)
        voz.encerrar()
        if os.path.exists("fala_temp_edge.mp3"):
            os.remove("fala_temp_edge.mp3")


if __name__ == "__main__":
    iniciar_ron()
