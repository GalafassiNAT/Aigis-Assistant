import os
from pathlib import Path

from fastembed import TextEmbedding

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "fastembed"

_model = None


def _resolve_cache_dir() -> str:
    """Resolve e cria o diretório persistente de cache do FastEmbed."""
    raw = os.getenv("FASTEMBED_CACHE_PATH", "").strip()
    cache_dir = Path(raw).expanduser() if raw else DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    return str(cache_dir)


def get_embedding(text: str) -> list[float]:
    """
    Gera um embedding vetorial de 384 dimensões otimizado para múltiplos idiomas (incluindo PT-BR).
    Modelo: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
    Cache persistente via FASTEMBED_CACHE_PATH (padrão: ~/.cache/fastembed).
    """
    global _model
    if _model is None:
        _model = TextEmbedding(
            model_name=DEFAULT_EMBEDDING_MODEL,
            cache_dir=_resolve_cache_dir(),
        )

    embedding = next(iter(_model.embed([text])))
    return embedding.tolist()
