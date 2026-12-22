import tkinter as tk
from datetime import datetime
import math
import random
import threading
import queue
import time
import importlib
import ctypes
from PIL import Image, ImageDraw, ImageTk


class VisorRON35:
    def mostrar_imagem_chat(self, caminho_img):
        def _inserir():
            try:
                from PIL import Image, ImageTk

                img = Image.open(caminho_img)
                img.thumbnail((340, 340))
                foto = ImageTk.PhotoImage(img)

                if not hasattr(self, "_imagens_chat"):
                    self._imagens_chat = []
                self._imagens_chat.append(
                    foto
                )  # Mantém referência para não sumir da tela

                self.txt_historico.config(state="normal")
                self.txt_historico.insert("end", "\n")
                self.txt_historico.image_create("end", image=foto)
                self.txt_historico.insert("end", "\n\n")
                self.txt_historico.see("end")
                self.txt_historico.config(state="disabled")
            except Exception as e:
                self.escrever_chat("SISTEMA", f"[Erro ao exibir imagem no chat: {e}]")

        self.root.after(0, _inserir)

    def iniciar_holograma_geracao(self, texto_status="Gerando..."):
        def _criar():
            self._holo_ativo = True
            self._holo_prog = 0.0
            self._holo_passo = 0

            self.txt_historico.configure(state="normal")
            self._holo_inicio = self.txt_historico.index("end-1c")
            self.txt_historico.insert("end", f"\n◌  {texto_status}  0%\n", "sistema")
            self._holo_fim = self.txt_historico.index("end-1c")
            self.txt_historico.see("end")
            self.txt_historico.configure(state="disabled")

            icones = ("◌", "◔", "◑", "◕", "●")

            def _animar():
                if not getattr(self, "_holo_ativo", False):
                    return
                self._holo_passo = (self._holo_passo + 1) % len(icones)
                self._holo_prog = min(97.0, self._holo_prog + 1.1)

                try:
                    self.txt_historico.configure(state="normal")
                    self.txt_historico.delete(self._holo_inicio, self._holo_fim)
                    self.txt_historico.insert(
                        self._holo_inicio,
                        f"\n{icones[self._holo_passo]}  {texto_status}  {int(self._holo_prog)}%\n",
                        "sistema",
                    )
                    self._holo_fim = self.txt_historico.index(
                        f"{self._holo_inicio} + 2 lines"
                    )
                    self.txt_historico.configure(state="disabled")
                except Exception:
                    pass

                self.root.after(140, _animar)

            _animar()

        self.root.after(0, _criar)

    def parar_holograma_geracao(self):
        def _remover():
            self._holo_ativo = False
            try:
                self.txt_historico.configure(state="normal")
                self.txt_historico.delete(self._holo_inicio, self._holo_fim)
                self.txt_historico.configure(state="disabled")
            except Exception:
                pass

        self.root.after(0, _remover)

    def __init__(self, on_enviar_mensagem, on_interromper):
        self.on_enviar_mensagem = on_enviar_mensagem
        self.on_interromper = on_interromper

        self.root = tk.Tk()
        self.root.title("RON-35 // Interface Neural e Visor")
        self.root.geometry("1120x620")
        self.root.minsize(900, 500)
        self.root.configure(bg="#090B10")

        self.estado = "PARADO"
        self.emocao = "NORMAL"
        self.fuxicando = False
        self.ultimo_teclado = 0.0

        self.olho_x = 0.0
        self.olho_y = 0.0
        self.alvo_x = 0.0
        self.alvo_y = 0.0
        self.piscando = 0.0
        self.prox_piscada = 2.0
        self.prox_olhar = 1.5
        self.fase = 0.0

        self.fila_ui = queue.Queue()

        self._montar_layout()
        self._aplicar_barra_escura()
        self.root.bind("<Escape>", lambda e: self._acionar_interrupcao())
        self.root.protocol("WM_DELETE_WINDOW", self._ao_fechar)

        self._loop_animacao()

    def _aplicar_barra_escura(self):
        try:
            self.root.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, 20, ctypes.byref(ctypes.c_int(1)), 4
            )
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, 35, ctypes.byref(ctypes.c_int(0x00000000)), 4
            )
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, 34, ctypes.byref(ctypes.c_int(0x001F1F1F)), 4
            )
        except Exception:
            pass

    def _montar_layout(self):
        import customtkinter as ctk

        ctk.set_appearance_mode("dark")
        self.root.configure(bg="#050608")

        self.container = tk.Frame(self.root, bg="#050608")
        self.container.pack(fill="both", expand=True, padx=16, pady=16)

        self.container.columnconfigure(0, weight=1, uniform="metade")
        self.container.columnconfigure(1, weight=1, uniform="metade")
        self.container.rowconfigure(0, weight=1)

        # ==================== METADE ESQUERDA: VISOR OLED PURO ====================
        self.frame_visor = ctk.CTkFrame(
            self.container,
            fg_color="#000000",
            border_color="#1D2028",
            border_width=1,
            corner_radius=18,
        )
        self.frame_visor.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        hud_top = tk.Frame(self.frame_visor, bg="#000000")
        hud_top.pack(fill="x", padx=20, pady=(16, 0))

        self.lbl_status = tk.Label(
            hud_top,
            text="● ONLINE // AGUARDANDO",
            font=("Consolas", 10, "bold"),
            fg="#F4F5F7",
            bg="#000000",
        )
        self.lbl_status.pack(side="left")

        self.lbl_relogio = tk.Label(
            hud_top,
            text="00:00:00",
            font=("Consolas", 10, "bold"),
            fg="#6E7685",
            bg="#000000",
        )
        self.lbl_relogio.pack(side="right")

        self.canvas = tk.Canvas(self.frame_visor, bg="#000000", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=18, pady=10)

        self.lbl_emocao = tk.Label(
            self.frame_visor,
            text="HUMOR: NORMAL   |   [ESC] SILENCIAR",
            font=("Consolas", 9, "bold"),
            fg="#8B93A2",
            bg="#000000",
        )
        self.lbl_emocao.pack(side="bottom", pady=(0, 14))

        def _falar_sem_chamar(event=None):
            import ron_ouvidos

            ron_ouvidos.ativar_escuta_agora()
            self.btn_mic.configure(
                text="●  OUVINDO VOCÊ...", fg_color="#F4F5F7", text_color="#050608"
            )
            self.root.after(
                4500,
                lambda: self.btn_mic.configure(
                    text="🎤  FALAR AGORA (F2)",
                    fg_color="#12141A",
                    text_color="#F4F5F7",
                ),
            )

        self.btn_mic = ctk.CTkButton(
            self.frame_visor,
            text="🎤  FALAR AGORA (F2)",
            command=_falar_sem_chamar,
            font=("Segoe UI", 11, "bold"),
            fg_color="#12141A",
            hover_color="#1E222D",
            text_color="#F4F5F7",
            border_color="#2A2F3D",
            border_width=1,
            corner_radius=20,
            height=34,
            width=190,
        )
        self.btn_mic.pack(side="bottom", pady=(0, 8))
        self.root.bind("<F2>", _falar_sem_chamar)

        # ==================== METADE DIREITA: PAINEL LIQUID GLASS / OBSIDIAN ====================
        self.frame_chat = ctk.CTkFrame(
            self.container,
            fg_color="#0B0D11",
            border_color="#222630",
            border_width=1,
            corner_radius=18,
        )
        self.frame_chat.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        # Cabeçalho Liquid Glass translúcido
        chat_top = ctk.CTkFrame(
            self.frame_chat,
            fg_color="#11141B",
            border_color="#1E222C",
            border_width=1,
            corner_radius=12,
            height=46,
        )
        chat_top.pack(fill="x", padx=12, pady=(12, 6))
        chat_top.pack_propagate(False)

        tk.Label(
            chat_top,
            text="✦ RON-35",
            font=("Segoe UI", 11, "bold"),
            fg="#F4F5F7",
            bg="#11141B",
        ).pack(side="left", padx=(14, 6))

        tk.Label(
            chat_top,
            text="NEURAL STUDIO",
            font=("Consolas", 8, "bold"),
            fg="#6E7685",
            bg="#11141B",
        ).pack(side="left")

        # Botões de ação minimalistas em vidro escuro
        estilo_pill_acao = dict(
            font=("Segoe UI", 10, "bold"),
            fg_color="#181C26",
            hover_color="#262C3B",
            text_color="#D0D6E0",
            border_color="#2A303F",
            border_width=1,
            corner_radius=10,
            height=26,
            width=58,
        )

        ctk.CTkButton(
            chat_top, text="Limpar", command=self.limpar_chat, **estilo_pill_acao
        ).pack(side="right", padx=(3, 10))
        ctk.CTkButton(
            chat_top,
            text="Parar",
            command=self._acionar_interrupcao,
            **estilo_pill_acao,
        ).pack(side="right", padx=3)
        ctk.CTkButton(
            chat_top,
            text="+ Treino",
            command=lambda: threading.Thread(
                target=self._on_enviar_mensagem, args=("+",), daemon=True
            ).start(),
            **estilo_pill_acao,
        ).pack(side="right", padx=3)

        # Pílulas Liquid Glass de seleção de motor de imagem (Branco Gelo / Vidro Escuro)
        self.motor_imagem = tk.StringVar(value="flux-2-klein")
        frame_motores = tk.Frame(chat_top, bg="#11141B")
        frame_motores.pack(side="right", padx=(0, 8))

        self._botoes_motor = {}
        opcoes_motor = [
            ("flux-2-klein", "FLUX 2"),
            ("gptimage", "GPT-IMG"),
            ("turbo", "TURBO"),
        ]

        def _selecionar_motor(mod_id):
            self.motor_imagem.set(mod_id)
            for k, btn in self._botoes_motor.items():
                if k == mod_id:
                    btn.configure(
                        fg_color="#F4F5F7",
                        hover_color="#FFFFFF",
                        text_color="#050608",
                        border_color="#FFFFFF",
                    )
                else:
                    btn.configure(
                        fg_color="#161922",
                        hover_color="#202533",
                        text_color="#8B93A2",
                        border_color="#262B38",
                    )

        for mod_id, rotulo in opcoes_motor:
            b = ctk.CTkButton(
                frame_motores,
                text=rotulo,
                command=lambda m=mod_id: _selecionar_motor(m),
                font=("Segoe UI", 9, "bold"),
                border_width=1,
                corner_radius=12,
                height=24,
                width=58,
            )
            b.pack(side="left", padx=2)
            self._botoes_motor[mod_id] = b

        _selecionar_motor("flux-2-klein")

        # Área central do chat
        chat_body = tk.Frame(self.frame_chat, bg="#0B0D11")
        chat_body.pack(fill="both", expand=True, padx=16, pady=(6, 6))

        self.txt_historico = tk.Text(
            chat_body,
            wrap="word",
            font=("Segoe UI", 11),
            bg="#0B0D11",
            fg="#E4E7EC",
            insertbackground="#FFFFFF",
            selectbackground="#2A303F",
            selectforeground="#FFFFFF",
            bd=0,
            padx=6,
            pady=6,
            spacing1=5,
            spacing3=10,
            state="disabled",
            cursor="arrow",
        )
        self.txt_historico.pack(fill="both", expand=True)

        # Tipografia Liquid Glass monocromática
        self.txt_historico.tag_configure(
            "gui", foreground="#8B93A2", font=("Segoe UI", 10, "bold")
        )
        self.txt_historico.tag_configure(
            "ron_nome", foreground="#FFFFFF", font=("Segoe UI", 10, "bold")
        )
        self.txt_historico.tag_configure(
            "ron_texto", foreground="#E4E7EC", font=("Segoe UI", 11)
        )
        self.txt_historico.tag_configure(
            "sistema", foreground="#687080", font=("Consolas", 9, "italic")
        )

        # Barra de digitação flutuante arredondada (Liquid Glass Input)
        # Barra de digitação limpa e visível
        input_borda = ctk.CTkFrame(
            self.frame_chat,
            fg_color="#13161F",
            border_color="#2B3140",
            border_width=1,
            corner_radius=18,
        )
        input_borda.pack(fill="x", padx=14, pady=(6, 14))

        self.entrada = ctk.CTkEntry(
            input_borda,
            placeholder_text="Converse com o RON-35...",
            placeholder_text_color="#5C6475",
            font=("Segoe UI", 15),
            fg_color="#13161F",
            text_color="#FFFFFF",
            border_width=0,
            height=42,
        )
        self.entrada.pack(side="left", fill="x", expand=True, padx=(14, 8), pady=6)
        self.entrada.bind("<Return>", self._enviar_evento)
        self.entrada.bind("<KeyRelease>", self._ao_digitar)
        self.entrada.bind(
            "<FocusIn>", lambda e: input_borda.configure(border_color="#6E7685")
        )
        self.entrada.bind(
            "<FocusOut>", lambda e: input_borda.configure(border_color="#2B3140")
        )
        self.entrada.focus_set()

        ctk.CTkButton(
            input_borda,
            text="↑",
            font=("Segoe UI", 14, "bold"),
            fg_color="#F4F5F7",
            hover_color="#FFFFFF",
            text_color="#050608",
            corner_radius=17,
            width=34,
            height=34,
            command=self._enviar_evento,
        ).pack(side="right", padx=(4, 6), pady=6)  # Barra de digitação limpa e visível

    def definir(self, estado=None, emocao=None):
        self.fila_ui.put(("ESTADO", (estado, emocao)))

    def escrever_chat(self, autor, texto, tag="ron_texto"):
        prefixo = "\n\n" if autor == "VOCÊ" else ""
        self.fila_ui.put(("CHAT", (f"{prefixo}{autor}", texto, tag)))

    def anexar_stream(self, pedaco):
        self.fila_ui.put(("STREAM", pedaco))

    def limpar_chat(self):
        self.txt_historico.configure(state="normal")
        self.txt_historico.delete("1.0", "end")
        self.txt_historico.configure(state="disabled")

    def recarregar_layout(self):
        import ron_visor

        importlib.reload(ron_visor)
        self._montar_layout = ron_visor.VisorRON35._montar_layout.__get__(self)
        self._loop_animacao = ron_visor.VisorRON35._loop_animacao.__get__(self)
        self._desenhar_retangulo_arredondado = (
            ron_visor.VisorRON35._desenhar_retangulo_arredondado.__get__(self)
        )
        for widget in self.root.winfo_children():
            widget.destroy()
        self._montar_layout()
        self.escrever_chat("SISTEMA", "[VISOR: Layout recarregado em tempo real!]")

        importlib.reload(ron_visor)
        self._montar_layout = ron_visor.VisorRON35._montar_layout.__get__(self)
        self._loop_animacao = ron_visor.VisorRON35._loop_animacao.__get__(self)
        for widget in self.root.winfo_children():
            widget.destroy()
        self._montar_layout()
        self.escrever_chat("SISTEMA", "[VISOR: Layout recarregado em tempo real!]")

    def iniciar_loop(self):
        self.root.mainloop()

    def _ao_digitar(self, event=None):
        if event and event.keysym in (
            "Return",
            "Escape",
            "Shift_L",
            "Shift_R",
            "Control_L",
            "Control_R",
        ):
            return
        if self.entrada.get().strip():
            self.fuxicando = True
            self.ultimo_teclado = time.perf_counter()
        else:
            self.fuxicando = False

    def _enviar_evento(self, event=None):
        texto = self.entrada.get().strip()
        if not texto:
            return
        self.entrada.delete(0, "end")
        self.fuxicando = False
        if texto.lower() in ["/l", "/limpar"]:
            self.limpar_chat()
            return
        self._inserir_no_texto("\n\nVocê: ", texto + "\n", "gui", "ron_texto")
        threading.Thread(
            target=self.on_enviar_mensagem, args=(texto,), daemon=True
        ).start()

    def _acionar_interrupcao(self):

        self.on_interromper()

    def _ao_fechar(self):
        self.on_interromper()
        threading.Thread(
            target=self.on_enviar_mensagem, args=("sair",), daemon=True
        ).start()
        self.root.after(300, self.root.destroy)

    def _inserir_no_texto(self, prefixo, corpo, tag_pref, tag_corpo):
        self.txt_historico.configure(state="normal")
        if prefixo:
            self.txt_historico.insert("end", prefixo, tag_pref)
        self.txt_historico.insert("end", corpo, tag_corpo)
        self.txt_historico.see("end")
        self.txt_historico.configure(state="disabled")

    def _desenhar_retangulo_arredondado(self, x1, y1, x2, y2, raio, **kwargs):
        w = max(4, int(abs(x2 - x1)))
        h = max(4, int(abs(y2 - y1)))
        r = int(min(raio, w / 2, h / 2))
        cor = kwargs.get("fill", "#FFFFFF")
        # Renderiza em 4x de resolução para bordas 100% lisas sem serrilhado
        escala = 4
        img = Image.new("RGBA", (w * escala, h * escala), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle(
            [0, 0, w * escala - 1, h * escala - 1],
            radius=r * escala,
            fill=cor,
        )
        img_suave = img.resize((w, h), Image.Resampling.LANCZOS)
        foto = ImageTk.PhotoImage(img_suave)
        if not hasattr(self, "_cache_imgs"):
            self._cache_imgs = []
        self._cache_imgs.append(foto)
        if len(self._cache_imgs) > 10:
            self._cache_imgs.pop(0)
        self.canvas.create_image(x1, y1, image=foto, anchor="nw")

    def _loop_animacao(self):
        agora = time.perf_counter()
        while not self.fila_ui.empty():
            tipo, dado = self.fila_ui.get_nowait()
            if tipo == "ESTADO":
                est, emo = dado
                if est:
                    self.estado = est
                if emo:
                    self.emocao = emo
            elif tipo == "CHAT":
                autor, texto, tag = dado
                if autor == "SISTEMA":
                    self._inserir_no_texto("", f"{texto}\n", "sistema", "sistema")
                elif autor == "RON":
                    self._inserir_no_texto(
                        f"\nRON-35 [{self.emocao}]: ", texto, "ron_nome", "ron_texto"
                    )
                else:
                    self._inserir_no_texto(f"{autor}: ", texto + "\n", "gui", tag)
            elif tipo == "STREAM":
                self._inserir_no_texto("", dado, "ron_texto", "ron_texto")

        self.lbl_relogio.configure(text=datetime.now().strftime("%H:%M:%S"))
        status_texto = {
            "PARADO": ("● ONLINE // AGUARDANDO", "#FFFFFF"),
            "PENSANDO": ("◉ PROCESSANDO PENSAMENTO...", "#D4D4D4"),
            "PESQUISANDO": ("◎ PESQUISANDO NA INTERNET...", "#E5E5E5"),
            "FALANDO": ("▶ FALANDO AGORA...", "#FFFFFF"),
        }.get(self.estado, ("● ONLINE", "#FFFFFF"))

        if (
            self.fuxicando
            and (agora - self.ultimo_teclado) < 1.8
            and self.estado == "PARADO"
        ):
            self.lbl_status.configure(
                text="👀 FUXICANDO O QUE VOCÊ DIGITA...", fg="#FFFFFF"
            )
        else:
            self.fuxicando = False
            self.lbl_status.configure(text=status_texto[0], fg=status_texto[1])

        self.lbl_emocao.configure(
            text=f"HUMOR: {self.emocao}  |  [ESC] INTERROMPER VOZ"
        )

        self.fase += 0.08
        if self.fuxicando:
            self.alvo_x = 58.0
            self.alvo_y = 22.0 + math.sin(self.fase * 1.6) * 4.0
        elif self.estado in ("PENSANDO", "PESQUISANDO"):
            self.alvo_x = math.sin(self.fase * 0.9) * 32.0
            self.alvo_y = -28.0
        elif self.estado == "FALANDO":
            self.alvo_x = math.sin(self.fase * 0.5) * 10.0
            self.alvo_y = math.sin(self.fase * 2.2) * 5.0
        else:
            if agora > self.prox_olhar:
                self.alvo_x = random.uniform(-26, 26)
                self.alvo_y = random.uniform(-14, 14)
                self.prox_olhar = agora + random.uniform(2.0, 4.5)

        self.olho_x += (self.alvo_x - self.olho_x) * 0.16
        self.olho_y += (self.alvo_y - self.olho_y) * 0.16

        if agora > self.prox_piscada and self.piscando <= 0.0:
            self.piscando = 1.0
            self.prox_piscada = agora + random.uniform(2.8, 5.5)
        if self.piscando > 0.0:
            self.piscando = max(0.0, self.piscando - 0.18)

        self.canvas.delete("all")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w > 50 and h > 50:
            cx, cy = w / 2 + self.olho_x, h * 0.45 + self.olho_y
            cor_olho, cor_brilho = "#FFFFFF", "#525252"
            if self.emocao == "BRAVO":
                cor_olho, cor_brilho = "#EF4444", "#991B1B"
            elif self.emocao == "FELIZ":
                cor_olho, cor_brilho = "#FFFFFF", "#A3A3A3"
            elif self.emocao == "TRISTE":
                cor_olho, cor_brilho = "#D4D4D4", "#404040"

            larg_olho, alt_base = min(92, w * 0.19), min(112, h * 0.25)
            espaco = larg_olho * 0.72
            fator_abertura = max(0.08, 1.0 - self.piscando) * (
                0.78 if self.emocao == "FELIZ" else 1.0
            )
            alt_olho = alt_base * fator_abertura

            for lado in (-1, 1):
                ox, oy = cx + lado * espaco, cy
                escala_persp = (
                    1.08
                    if (self.fuxicando and lado == 1)
                    else (0.94 if self.fuxicando else 1.0)
                )
                # Efeito elástico quando fala ou está feliz
                pulso = (
                    (1.0 + math.sin(self.fase * 3.0) * 0.03)
                    if self.estado == "FALANDO"
                    else 1.0
                )
                lw = larg_olho * escala_persp * pulso
                lh = alt_olho * escala_persp * (2.0 - pulso)
                x1, y1, x2, y2 = ox - lw / 2, oy - lh / 2, ox + lw / 2, oy + lh / 2

                # Olho OLED com cantos perfeitamente redondos (estilo Cozmo)
                self._desenhar_retangulo_arredondado(
                    x1, y1, x2, y2, raio=34, fill=cor_olho, outline=""
                )

                if self.piscando < 0.5:
                    if self.emocao == "FELIZ":
                        self.canvas.create_oval(
                            x1 - 6,
                            oy + lh * 0.15,
                            x2 + 6,
                            y2 + lh * 0.65,
                            fill="#05070A",
                            outline="",
                        )
                    elif self.emocao == "BRAVO":
                        if lado == -1:
                            self.canvas.create_polygon(
                                x1 - 5,
                                y1 - 5,
                                x2 + 5,
                                y1 - 5,
                                x2 + 5,
                                y1 + lh * 0.42,
                                fill="#05070A",
                            )
                        else:
                            self.canvas.create_polygon(
                                x1 - 5,
                                y1 - 5,
                                x2 + 5,
                                y1 - 5,
                                x1 - 5,
                                y1 + lh * 0.42,
                                fill="#05070A",
                            )
                    elif self.emocao == "TRISTE":
                        if lado == -1:
                            self.canvas.create_polygon(
                                x1 - 5,
                                y1 - 5,
                                x2 + 5,
                                y1 - 5,
                                x1 - 5,
                                y1 + lh * 0.38,
                                fill="#05070A",
                            )
                        else:
                            self.canvas.create_polygon(
                                x1 - 5,
                                y1 - 5,
                                x2 + 5,
                                y1 - 5,
                                x2 + 5,
                                y1 + lh * 0.38,
                                fill="#05070A",
                            )

            base_onda_y, num_barras = h * 0.80, 24
            larg_total_ondas = min(320, w * 0.65)
            inicio_x, passo = (w - larg_total_ondas) / 2, larg_total_ondas / num_barras

            for i in range(num_barras):
                bx = inicio_x + i * passo
                if self.estado == "FALANDO":
                    amp, cor_barra = (
                        (abs(math.sin(self.fase * 2.5 + i * 0.55)) * 26 + 6),
                        "#F8FAFC",
                    )
                elif self.estado in ("PENSANDO", "PESQUISANDO"):
                    amp, cor_barra = (
                        (abs(math.sin(self.fase * 1.5 + i * 0.3)) * 10 + 3),
                        "#CBD5E1",
                    )
                else:
                    amp, cor_barra = (
                        3 + abs(math.sin(self.fase * 0.4 + i * 0.2)) * 2,
                        "#262626",
                    )
                self.canvas.create_line(
                    bx,
                    base_onda_y - amp,
                    bx,
                    base_onda_y + amp,
                    fill=cor_barra,
                    width=4,
                    capstyle="round",
                )

        self.root.after(16, self._loop_animacao)
