import os
import re
import time
import base64
import urllib.parse
import requests
import trimesh
import numpy as np

CHAVE_POLLINATIONS = os.getenv("API_KEY", "")
CHAVE_TRIPO = os.getenv("API_KEY", "")
CHAVE_HF = os.getenv("API_KEY", "")


PASTA_SAIDA = os.path.join(os.path.dirname(__file__), "criacoes_ron")
os.makedirs(PASTA_SAIDA, exist_ok=True)


def _nome_seguro(texto, extensao):
    limpo = re.sub(r"[^a-zA-Z0-9_-]+", "_", texto.strip().lower())[:35].strip("_")
    if not limpo:
        limpo = "criacao"
    return os.path.join(PASTA_SAIDA, f"{limpo}_{int(time.time())}.{extensao}")


def decidir_intencao_contextual(fala_atual, historico_recente, cliente_groq):
    """Analisa o contexto da conversa para decidir se o usuário quer conversar, gerar/ajustar imagem, 3D ou texto."""
    import json

    contexto_str = ""
    for msg in historico_recente[-6:]:
        papel = "Gui" if msg.get("role") == "user" else "RON-35"
        txt = str(msg.get("content", ""))[:220]
        contexto_str += f"{papel}: {txt}\n"

    prompt_roteador = (
        "Você é o roteador de intenções do RON-35. Analise o histórico recente e a última mensagem do usuário.\n"
        "Decida se o usuário está pedindo para GERAR ou MODIFICAR/AJUSTAR algo visual/físico agora, ou se é apenas CONVERSA.\n"
        "Responda APENAS um JSON válido neste formato exato:\n"
        '{"acao": "CONVERSA" | "IMAGEM" | "MODELO_3D" | "TEXTO", "descricao": "descrição completa combinando o contexto anterior com o ajuste solicitado"}\n\n'
        "Regras:\n"
        "- Se o usuário pedir para mudar, ajustar, refazer ou detalhar uma peça 3D ou imagem que acabou de ser gerada no histórico, mantenha a mesma ação (MODELO_3D ou IMAGEM) e junte o objeto original + a modificação na 'descricao'.\n"
        "- Se o usuário apenas fizer uma pergunta, elogio, comentário ou bate-papo normal, use 'CONVERSA'."
    )

    try:
        r = cliente_groq.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": prompt_roteador},
                {
                    "role": "user",
                    "content": f"HISTÓRICO RECENTE:\n{contexto_str}\nMENSAGEM ATUAL DO USUÁRIO:\n{fala_atual}",
                },
            ],
            max_tokens=180,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        raw = next(iter(r.choices)).message.content.strip()
        raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
        dados = json.loads(raw)
        print(f"[ROTEADOR] {dados}")
        return dados.get("acao", "CONVERSA"), dados.get("descricao", fala_atual)
    except Exception as e:
        print(f"[ROTEADOR ERRO]: {e}")
        f_low = fala_atual.lower()
        if "3d" in f_low or "stl" in f_low:
            return "MODELO_3D", fala_atual
        if any(w in f_low for w in ("imagem", "desenha", "desenhe", "foto", "arte")):
            return "IMAGEM", fala_atual
        return "CONVERSA", fala_atual


def gerar_imagem_ron(
    pedido_usuario,
    cliente_groq=None,
    chave_gemini=None,
    callback_imagem=None,
    motor_preferido="flux-2-klein",
):
    """Cria imagens em alta definição via Pollinations API (FLUX.2 Klein / GPT Image) e exibe direto no chat."""
    prompt_en = pedido_usuario
    try:
        if cliente_groq is not None:
            r = cliente_groq.chat.completions.create(
                model="qwen/qwen3.8-27b",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Você é um diretor de fotografia e artista conceitual. Traduza e expanda o pedido do usuário "
                            "em um prompt visual rico e fiel em inglês (40 a 60 palavras), respeitando 100% o tema, cenário e estilo "
                            "que o usuário pediu (nunca adicione robôs ou elementos futuristas se o usuário não pediu). "
                            "Inclua iluminação natural ou cinematográfica adequada à cena, alta nitidez, texturas realistas e composição equilibrada. "
                            "Responda APENAS o prompt em inglês."
                        ),
                    },
                    {"role": "user", "content": pedido_usuario},
                ],
                max_tokens=130,
                temperature=0.65,
            )
            prompt_en = r.choices[0].message.content.strip()
    except Exception:
        pass

    caminho_salvo = None

    # 1. Motor principal autenticado via Pollinations API (FLUX.2 Klein -> GPT Image -> FLUX, sem marca d'água)
    if CHAVE_POLLINATIONS and CHAVE_POLLINATIONS.startswith(("sk_", "pk_")):
        headers = {"Authorization": f"Bearer {CHAVE_POLLINATIONS}"}
        modelos_fila = [motor_preferido] + [
            m
            for m in ["flux-2-klein", "gptimage", "flux", "turbo"]
            if m != motor_preferido
        ]
        for mod_img in modelos_fila:
            try:
                url = (
                    "https://"
                    + "gen.pollinations.ai/image/"
                    + urllib.parse.quote(prompt_en)
                    + f"?model={mod_img}&width=1024&height=1024&nologo=true"
                )
                resp = requests.get(url, headers=headers, timeout=45)
                if resp.status_code == 200 and len(resp.content) > 4000:
                    caminho_salvo = _nome_seguro(pedido_usuario, "jpg")
                    with open(caminho_salvo, "wb") as f:
                        f.write(resp.content)
                    print(f"[CRIADOR] Imagem gerada com sucesso pelo motor: {mod_img}")
                    break
            except Exception as e:
                print(f"[CRIADOR] Falha no motor {mod_img}: {e}")
                continue

    # 2. Fallback público caso a chave não esteja preenchida ou os créditos diários acabem
    if caminho_salvo is None:
        try:
            url_pub = (
                "https://"
                + "image.pollinations.ai/prompt/"
                + urllib.parse.quote(prompt_en)
                + "?width=1024&height=1024&model=flux&enhance=true&nologo=true"
            )
            resp = requests.get(url_pub, timeout=45)
            if resp.status_code == 200 and len(resp.content) > 2000:
                caminho_salvo = _nome_seguro(pedido_usuario, "jpg")
                with open(caminho_salvo, "wb") as f:
                    f.write(resp.content)
        except Exception as e:
            return f"[CRIAÇÃO FALHOU: Erro ao baixar imagem: {e}]"

    if caminho_salvo and os.path.exists(caminho_salvo):
        if callback_imagem is not None:
            callback_imagem(caminho_salvo)
        else:
            try:
                os.startfile(caminho_salvo)
            except Exception:
                pass
        return f"[CRIAÇÃO CONCLUÍDA: Imagem em alta definição gerada e exibida direto no chat! Arquivo: '{os.path.basename(caminho_salvo)}'.]"

    return "[CRIAÇÃO FALHOU: Os servidores de imagem demoraram para responder.]"


def escrever_texto_ron(pedido_usuario, cliente_groq):
    """Gera um texto, roteiro ou lista técnica completa e salva em criacoes_ron/*.txt."""
    try:
        r = cliente_groq.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": "Você é o módulo de redação técnica e criativa do RON-35. Escreva o texto completo, bem estruturado e detalhado conforme pedido pelo Gui em português do Brasil.",
                },
                {"role": "user", "content": pedido_usuario},
            ],
            max_tokens=1500,
            temperature=0.6,
        )
        conteudo = r.choices[0].message.content.strip()
        caminho = _nome_seguro(pedido_usuario, "txt")
        with open(caminho, "w", encoding="utf-8") as f:
            f.write(conteudo)
        try:
            os.startfile(caminho)
        except Exception:
            pass
        return f"[CRIAÇÃO CONCLUÍDA: Texto completo escrito e aberto na tela! Salvo em '{os.path.basename(caminho)}'.]"
    except Exception as e:
        return f"[CRIAÇÃO FALHOU: Erro ao gerar texto: {e}]"


def _abrir_estudio_3d_janela(caminho_glb, caminho_stl, titulo_peca):
    """Abre um Estúdio 3D interativo em Three.js dentro de uma janela própria estilo Liquid Glass."""
    import subprocess
    import sys

    with open(caminho_glb, "rb") as f:
        glb_b64 = base64.b64encode(f.read()).decode("ascii")

    url_three_js = "https://" + "cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js"
    url_orbit_js = (
        "https://"
        + "cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"
    )
    url_gltf_js = (
        "https://"
        + "cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/GLTFLoader.js"
    )

    html_estudio = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', sans-serif; }}
  body {{ background: #07080A; color: #F4F5F7; overflow: hidden; }}
  #canvas-container {{ width: 100vw; height: 100vh; }}
  .hud-top {{
    position: fixed; top: 16px; left: 16px; right: 16px;
    display: flex; justify-content: space-between; align-items: center;
    background: rgba(17, 20, 27, 0.72); backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 10px 16px;
  }}
  .titulo {{ font-size: 13px; font-weight: 600; letter-spacing: 0.5px; }}
  .sub {{ font-size: 11px; color: #8B93A2; margin-left: 8px; }}
  .hud-bottom {{
    position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%);
    display: flex; gap: 8px; background: rgba(17, 20, 27, 0.78);
    backdrop-filter: blur(14px); border: 1px solid rgba(255,255,255,0.1);
    border-radius: 999px; padding: 6px 10px;
  }}
  button {{
    background: #161922; color: #D0D6E0; border: 1px solid #262B38;
    border-radius: 999px; padding: 6px 14px; font-size: 11px; font-weight: 600;
    cursor: pointer; transition: 0.2s;
  }}
  button:hover, button.ativo {{ background: #F4F5F7; color: #050608; border-color: #FFFFFF; }}
</style>
<script src="{url_three_js}"></script>
<script src="{url_orbit_js}"></script>
<script src="{url_gltf_js}"></script>
</head>
<body>
<div class="hud-top">
  <div><span class="titulo">✦ RON-35 // ESTÚDIO 3D</span><span class="sub">{titulo_peca[:45]}</span></div>
  <div style="font-size:11px;color:#8B93A2;">Arraste para girar • Scroll para zoom</div>
</div>
<div id="canvas-container"></div>
<div class="hud-bottom">
  <button id="btn-textura" class="ativo" onclick="setModo('textura')">Original / PBR</button>
  <button id="btn-resina" onclick="setModo('resina')">Resina Impressão</button>
  <button id="btn-wire" onclick="setModo('wire')">Malha Wireframe</button>
  <button id="btn-girar" class="ativo" onclick="toggleGirar()">Auto-Rotação</button>
</div>

<script>
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x07080a);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.01, 100);
camera.position.set(1.8, 1.4, 2.2);

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.25;
document.getElementById('canvas-container').appendChild(renderer.domElement);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.autoRotate = true;
controls.autoRotateSpeed = 2.0;

scene.add(new THREE.AmbientLight(0xffffff, 0.95));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
keyLight.position.set(3, 5, 4);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0xaaccff, 1.1);
rimLight.position.set(-4, 2, -3);
scene.add(rimLight);

const grid = new THREE.GridHelper(3, 24, 0x262b38, 0x12151c);
grid.position.y = -0.65;
scene.add(grid);

let modeloRaiz = null;
const materiaisOriginais = new Map();
const matResina = new THREE.MeshStandardMaterial({{ color: 0xe6e9ef, roughness: 0.32, metalness: 0.15 }});
const matWire = new THREE.MeshBasicMaterial({{ color: 0xf4f5f7, wireframe: true }});

const bin = atob("{glb_b64}");
const bytes = new Uint8Array(bin.length);
for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);

const loader = new THREE.GLTFLoader();
loader.parse(bytes.buffer, '', (gltf) => {{
  modeloRaiz = gltf.scene;
  const box = new THREE.Box3().setFromObject(modeloRaiz);
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  modeloRaiz.position.sub(center);
  modeloRaiz.scale.setScalar(1.5 / (size || 1));
  modeloRaiz.traverse((n) => {{
    if (n.isMesh) materiaisOriginais.set(n, n.material);
  }});
  scene.add(modeloRaiz);
}});

window.setModo = (modo) => {{
  ['btn-textura', 'btn-resina', 'btn-wire'].forEach(id => document.getElementById(id).classList.remove('ativo'));
  if (!modeloRaiz) return;
  modeloRaiz.traverse((n) => {{
    if (!n.isMesh) return;
    if (modo === 'textura') {{ n.material = materiaisOriginais.get(n); document.getElementById('btn-textura').classList.add('ativo'); }}
    if (modo === 'resina') {{ n.material = matResina; document.getElementById('btn-resina').classList.add('ativo'); }}
    if (modo === 'wire') {{ n.material = matWire; document.getElementById('btn-wire').classList.add('ativo'); }}
  }});
}};

window.toggleGirar = () => {{
  controls.autoRotate = !controls.autoRotate;
  document.getElementById('btn-girar').classList.toggle('ativo');
}};

window.addEventListener('resize', () => {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}});

function animate() {{
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}}
animate();
</script>
</body>
</html>"""

    caminho_html = caminho_stl.replace(".stl", "_estudio3d.html")
    with open(caminho_html, "w", encoding="utf-8") as f:
        f.write(html_estudio)

    script_janela = (
        f"import webview; "
        f"webview.create_window('RON-35 // Estúdio 3D', r'{caminho_html}', width=860, height=640, background_color='#07080A'); "
        f"webview.start()"
    )
    subprocess.Popen([sys.executable, "-c", script_janela])


def gerar_modelo_3d_ron(pedido_usuario, cliente_groq, callback_imagem=None):
    """Gera render de produto via FLUX 2, reconstrói malha 3D neural (.GLB + .STL) e abre o Estúdio 3D Three.js."""
    from gradio_client import Client, handle_file

    prompt_en = pedido_usuario
    try:
        r = cliente_groq.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[
                {
                    "role": "system",
                    "content": "Traduza o pedido para inglês como um render 3D de produto isolado em fundo cinza sólido uniforme, iluminação de estúdio, sem texto (máx 25 palavras). Responda APENAS em inglês.",
                },
                {"role": "user", "content": pedido_usuario},
            ],
            max_tokens=80,
            temperature=0.3,
        )
        prompt_en = (
            next(iter(r.choices)).message.content.strip()
            + ", isolated single 3D object, solid neutral gray background, studio lighting"
        )
    except Exception:
        pass

    # 1. Gera imagem de referência limpa pelo Pollinations (com fallback entre motores)
    caminho_ref = _nome_seguro(pedido_usuario + "_ref", "jpg")
    img_ok = False
    headers = (
        {"Authorization": f"Bearer {CHAVE_POLLINATIONS}"}
        if CHAVE_POLLINATIONS.startswith(("sk_", "pk_"))
        else {}
    )

    for mod_img in ("flux-2-klein", "gptimage", "flux"):
        try:
            url_img = (
                "https://"
                + "gen.pollinations.ai/image/"
                + urllib.parse.quote(prompt_en)
                + f"?model={mod_img}&width=768&height=768&nologo=true"
            )
            resp = requests.get(url_img, headers=headers, timeout=45)
            if resp.status_code == 200 and len(resp.content) > 3000:
                with open(caminho_ref, "wb") as f:
                    f.write(resp.content)
                img_ok = True
                break
        except Exception:
            continue

    if not img_ok:
        try:
            url_pub = (
                "https://"
                + "image.pollinations.ai/prompt/"
                + urllib.parse.quote(prompt_en)
                + "?width=768&height=768&model=flux&nologo=true"
            )
            resp = requests.get(url_pub, timeout=45)
            if resp.status_code == 200 and len(resp.content) > 2000:
                with open(caminho_ref, "wb") as f:
                    f.write(resp.content)
                img_ok = True
        except Exception:
            pass

    if not img_ok:
        return (
            "[CRIAÇÃO FALHOU: Não consegui gerar a imagem base para reconstrução 3D.]"
        )

    # 2. Reconstrói a malha 3D ultra-detalhada via Hugging Face ZeroGPU (Hunyuan3D-2.1 / TRELLIS)
    caminho_glb = None
    hf_token = (
        CHAVE_HF if ("CHAVE_HF" in globals() and CHAVE_HF.startswith("hf_")) else None
    )

    for space_id in (
        "tencent/Hunyuan3D-2.1",
        "trellis-community/TRELLIS",
        "tencent/Hunyuan3D-2",
    ):
        try:
            print(f"[3D NEURAL] Esculpindo malha 3D via {space_id}...")
            cli = Client(space_id, token=hf_token)

            if "Hunyuan3D" in space_id:
                res = cli.predict(
                    image=handle_file(caminho_ref),
                    api_name="/shape_generation",
                )
            else:
                cli.predict(handle_file(caminho_ref), api_name="/preprocess_image")
                cli.predict(1, 7.5, 12, 3.0, 12, api_name="/image_to_3d")
                res = cli.predict(0.95, 1024, api_name="/extract_glb")

            # Extrai o caminho do arquivo .glb retornado (pode vir direto como string, dict ou tupla)
            def _achar_glb(obj):
                if isinstance(obj, str) and (
                    obj.endswith(".glb") or os.path.exists(obj)
                ):
                    return obj
                if isinstance(obj, dict):
                    for v in obj.values():
                        achado = _achar_glb(v)
                        if achado:
                            return achado
                if isinstance(obj, (list, tuple)):
                    for item in obj:
                        achado = _achar_glb(item)
                        if achado:
                            return achado
                return None

            caminho_glb = _achar_glb(res)
            if caminho_glb and os.path.exists(caminho_glb):
                print(f"[3D NEURAL] Malha concluída com sucesso em {space_id}!")
                break
        except Exception as e_sp:
            print(f"[3D NEURAL] {space_id} indisponível: {e_sp}")
            continue

    if not caminho_glb or not os.path.exists(caminho_glb):
        return "[CRIAÇÃO FALHOU: A cota gratuita de GPU 3D do Hugging Face atingiu o limite ou o servidor está ocupado no momento.]"

    # 3. Salva .GLB e exporta .STL pronto para fatiador + abre janela interativa Three.js
    caminho_glb_final = _nome_seguro(pedido_usuario, "glb")
    caminho_stl = caminho_glb_final.replace(".glb", ".stl")

    with open(caminho_glb, "rb") as f_in, open(caminho_glb_final, "wb") as f_out:
        f_out.write(f_in.read())

    cena_ou_malha = trimesh.load(caminho_glb_final)
    malha = (
        trimesh.util.concatenate(list(cena_ou_malha.geometry.values()))
        if isinstance(cena_ou_malha, trimesh.Scene)
        else cena_ou_malha
    )
    malha.export(caminho_stl)

    if callback_imagem is not None:
        callback_imagem(caminho_ref)

        try:
            _abrir_estudio_3d_janela(caminho_glb_final, caminho_stl, pedido_usuario)
        except Exception as e_win:
            print(f"[ESTÚDIO 3D] Aviso ao abrir janela: {e_win}")
            return (
                f"[CRIAÇÃO CONCLUÍDA: Modelo 3D neural de alta definição gerado, exibido no chat e aberto no Estúdio 3D interativo! "
                f"Arquivo pronto para impressão 3D salvo em 'criacoes_ron/{os.path.basename(caminho_stl)}'.]"
            )
