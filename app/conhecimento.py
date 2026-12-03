"""Base de conhecimento do RAG e recuperador TF-IDF.

Organização em disco:
    conhecimento/geral/*.json            -> vale para qualquer ferramenta (SHAP, LIME, salvaguardas)
    conhecimento/dominios/<nome>/*.json  -> específico de uma ferramenta (glossário, modelos)

Cada arquivo é uma lista de documentos com pelo menos "id", "titulo" e "texto". O "id"
permite a recuperação exata (ex.: o nome da variável); o "texto" é indexado para a busca
por similaridade.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import DIR_CONHECIMENTO


@dataclass
class Documento:
    id: str
    titulo: str
    texto: str
    tipo: str = "geral"
    fonte: str = ""  # de onde veio o conteúdo (artigo, documentação, metadados do domínio)
    modelos: list[str] = field(default_factory=list)
    codigos: dict[str, str] = field(default_factory=dict)


def normalizar(texto: str) -> str:
    """Minúsculas e sem acentos, para comparações tolerantes."""
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return sem_acento.lower()


def chave_nome(nome: str) -> str:
    return "".join(normalizar(nome).split())


def _carregar_pasta(pasta: Path) -> list[Documento]:
    docs = []
    for arquivo in sorted(pasta.glob("*.json")):
        for item in json.loads(arquivo.read_text(encoding="utf-8")):
            docs.append(
                Documento(
                    id=item["id"],
                    titulo=item.get("titulo", item["id"]),
                    texto=item["texto"],
                    tipo=item.get("tipo", "geral"),
                    fonte=item.get("fonte", ""),
                    modelos=item.get("modelos", []),
                    codigos=item.get("codigos", {}),
                )
            )
    return docs


class BaseConhecimento:
    def __init__(self, documentos: list[Documento]):
        self.documentos = documentos
        self.por_id: dict[str, list[Documento]] = {}
        self._por_chave: dict[str, str] = {}
        for doc in documentos:
            self.por_id.setdefault(doc.id, []).append(doc)
            self._por_chave.setdefault(chave_nome(doc.id), doc.id)
        # TF-IDF sobre título + texto, sem acentos. Bigramas ajudam com termos como
        # "valor esperado" ou "balanço hídrico".
        self._vetorizador = TfidfVectorizer(preprocessor=normalizar, ngram_range=(1, 2))
        self._matriz = self._vetorizador.fit_transform(
            [f"{d.titulo} {d.texto}" for d in documentos]
        )

    def id_canonico(self, nome: str) -> str | None:
        """Id do documento cujo nome coincide ignorando acentos, maiúsculas e espaços.
        Corrige grafias como 'cFaixaEtaría' lidas de uma imagem por um LLM multimodal."""
        return nome if nome in self.por_id else self._por_chave.get(chave_nome(nome))

    def buscar_exato(self, doc_id: str, modelo_id: str | None = None) -> Documento | None:
        candidatos = self.por_id.get(self.id_canonico(doc_id) or doc_id, [])
        if modelo_id:
            for doc in candidatos:
                if not doc.modelos or modelo_id in doc.modelos:
                    return doc
        return candidatos[0] if candidatos else None

    def buscar_similares(
        self, consulta: str, k: int, excluir: set[str], tipos: set[str] | None = None
    ) -> list[tuple[Documento, float]]:
        if k <= 0:
            return []
        scores = cosine_similarity(self._vetorizador.transform([consulta]), self._matriz)[0]
        ordem = scores.argsort()[::-1]
        resultado = []
        for i in ordem:
            doc = self.documentos[i]
            if doc.id in excluir or scores[i] <= 0:
                continue
            if tipos and doc.tipo not in tipos:
                continue
            resultado.append((doc, float(scores[i])))
            if len(resultado) == k:
                break
        return resultado


def dominios_disponiveis() -> list[str]:
    pasta = DIR_CONHECIMENTO / "dominios"
    return sorted(p.name for p in pasta.iterdir() if p.is_dir()) if pasta.exists() else []


@lru_cache(maxsize=16)
def carregar_base(dominio: str | None) -> BaseConhecimento:
    docs = _carregar_pasta(DIR_CONHECIMENTO / "geral")
    if dominio:
        pasta = DIR_CONHECIMENTO / "dominios" / dominio
        if not pasta.is_dir():
            raise ValueError(
                f"Domínio de conhecimento '{dominio}' não existe. Disponíveis: {dominios_disponiveis()}"
            )
        docs += _carregar_pasta(pasta)
    return BaseConhecimento(docs)
