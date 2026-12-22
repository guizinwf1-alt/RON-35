import os
import time
import json
import chromadb
import ollama

PASTA_BANCO = os.path.join(os.path.dirname(__file__), "banco_vetorial_ron")
cliente_chroma = chromadb.PersistentClient(path=PASTA_BANCO)
colecao = cliente_chroma.get_or_create_collection(
    name="memorias_ron35",
    metadata={"hnsw:space": "cosine"},
)


def _gerar_embedding_texto(texto):
    try:
        resp = ollama.embeddings(model="nomic-embed-text", prompt=texto)
        return resp["embedding"]
    except Exception:
        return None


def salvar_memoria_associativa(fato, pessoa="Gui", categoria="fato"):
    """Salva um fato associado exclusivamente a uma pessoa (ou 'Global'), evitando duplicatas semânticas."""
    fato_limpo = fato.strip()
    if len(fato_limpo) < 5:
        return False

    vetor = _gerar_embedding_texto(fato_limpo)
    if vetor is None:
        return False

    # Verifica se já existe uma memória muito parecida para essa mesma pessoa (evita duplicatas)
    existentes = colecao.query(
        query_embeddings=[vetor],
        n_results=1,
        where={"pessoa": pessoa},
    )
    if existentes and existentes["distances"] and existentes["distances"][0]:
        distancia = existentes["distances"][0][0]
        if distancia < 0.14:  # Já existe um fato praticamente idêntico para essa pessoa
            id_antigo = existentes["ids"][0][0]
            colecao.update(
                ids=[id_antigo],
                embeddings=[vetor],
                documents=[fato_limpo],
                metadatas=[
                    {"pessoa": pessoa, "categoria": categoria, "timestamp": time.time()}
                ],
            )
            return True

    novo_id = f"mem_{pessoa}_{int(time.time() * 1000)}"
    colecao.add(
        ids=[novo_id],
        embeddings=[vetor],
        documents=[fato_limpo],
        metadatas=[
            {"pessoa": pessoa, "categoria": categoria, "timestamp": time.time()}
        ],
    )
    print(f"[MEMÓRIA NEURAL - {pessoa}]: {fato_limpo}")
    return True


def buscar_memorias_conectadas(consulta, pessoa="Gui", limite=5):
    """Busca as memórias mais conectadas semanticamente com a conversa atual, isoladas por pessoa + Global."""
    if colecao.count() == 0:
        return ""

    vetor = _gerar_embedding_texto(consulta)
    if vetor is None:
        return ""

    # Busca memórias exclusivas da pessoa que está falando agora
    res_pessoa = colecao.query(
        query_embeddings=[vetor],
        n_results=limite,
        where={"pessoa": pessoa},
    )

    # Busca também memórias globais do ambiente/RON-35
    res_global = colecao.query(
        query_embeddings=[vetor],
        n_results=2,
        where={"pessoa": "Global"},
    )

    linhas_pessoa = []
    if res_pessoa and res_pessoa["documents"] and res_pessoa["documents"][0]:
        for doc, dist in zip(res_pessoa["documents"][0], res_pessoa["distances"][0]):
            if dist < 0.68:
                linhas_pessoa.append(f"- {doc}")

    linhas_global = []
    if res_global and res_global["documents"] and res_global["documents"][0]:
        for doc, dist in zip(res_global["documents"][0], res_global["distances"][0]):
            if dist < 0.65:
                linhas_global.append(f"- {doc}")

    blocos = []
    if linhas_pessoa:
        blocos.append(
            f"[MEMÓRIAS EXCLUSIVAS DE {pessoa.upper()}]:\n" + "\n".join(linhas_pessoa)
        )
    if linhas_global:
        blocos.append(
            "[MEMÓRIAS GLOBAIS DO AMBIENTE/RON-35]:\n" + "\n".join(linhas_global)
        )

    return "\n\n".join(blocos)


def migrar_json_antigo(caminho_json):
    """Importa uma única vez os fatos antigos do memorias_ron.json para o banco vetorial."""
    if not os.path.exists(caminho_json) or colecao.count() > 0:
        return
    try:
        with open(caminho_json, "r", encoding="utf-8") as f:
            dados = json.load(f)
        for fato in dados.get("fatos_permanentes", []):
            salvar_memoria_associativa(fato, pessoa="Gui", categoria="fato")
        for evento in dados.get("diario", [])[-15:]:
            texto_ev = (
                evento.get("evento", "") if isinstance(evento, dict) else str(evento)
            )
            if texto_ev:
                salvar_memoria_associativa(texto_ev, pessoa="Gui", categoria="diario")
        print("[MEMÓRIA NEURAL] Migração inicial concluída com sucesso!")
    except Exception as e:
        print(f"[MEMÓRIA NEURAL] Aviso na migração: {e}")
