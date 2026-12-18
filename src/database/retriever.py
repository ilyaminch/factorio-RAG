"""Поиск контекста в Qdrant для RAG-сервиса и Streamlit."""

import os
import re
from collections import Counter
from math import log1p
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from src.config import Settings
from src.contracts import ProjectError, SearchHit


ROOT = Path(__file__).resolve().parents[2]
WORDS = re.compile(r'[^\W_]+')
RERANK_CANDIDATES = 30
ITEM_ALIASES = {
    'yellow belt': 'transport belt',
    'red belt': 'fast transport belt',
    'blue belt': 'express transport belt',
    'green belt': 'turbo transport belt',
    'yellow transport belt': 'transport belt',
    'red transport belt': 'fast transport belt',
    'blue transport belt': 'express transport belt',
    'green transport belt': 'turbo transport belt',
    'yellow underground belt': 'underground belt',
    'red underground belt': 'fast underground belt',
    'blue underground belt': 'express underground belt',
    'green underground belt': 'turbo underground belt',
    'green circuit': 'electronic circuit',
    'red circuit': 'advanced circuit',
    'blue circuit': 'processing unit',
}
ALIAS_PATTERN = re.compile(
    r'\b(' + '|'.join(re.escape(alias) for alias in sorted(ITEM_ALIASES, key=len, reverse=True))
    + r')s?\b', re.IGNORECASE,
)
CRAFT_TARGET = re.compile(
    r'\b(?:make|craft|build|recipe (?:for|of)|(?:ingredients|materials) (?:needed )?for)\s+'
    r'(?:(?:a|an|the|one|\d+)\s+)?(.+)', re.IGNORECASE,
)
RECIPE_OUTPUT = re.compile(r'^Recipe:[^\n]*?→\s*\d+(?:\.\d+)?\s+([^\n]+)', re.MULTILINE)


def _normalize_name(name):
    return ' '.join(WORDS.findall(name.casefold()))


def _item_hints(query):
    aliases = tuple(dict.fromkeys(ITEM_ALIASES[m[1].casefold()] for m in ALIAS_PATTERN.finditer(query)))
    canonical = ALIAS_PATTERN.sub(lambda m: ITEM_ALIASES[m[1].casefold()], query)
    target = CRAFT_TARGET.search(canonical)
    return aliases, _normalize_name(target[1]) if target else ''


def _is_craft_target(name, target):
    if not name or not target:
        return False
    plural = name[:-1] + 'ies' if name.endswith('y') else name + 's'
    return target == name or target == plural or target.startswith((name + ' ', plural + ' '))


def _rerank(query, hits, aliases=(), craft_target=''):
    """Учесть точные названия и слова запроса среди кандидатов E5."""
    query_tokens = WORDS.findall(query.casefold())
    query_terms = {word for word in query_tokens if len(word) > 3}
    query_phrase = f' {" ".join(query_tokens)} '

    def rank_score(hit):
        title = WORDS.findall(hit.payload['title'].casefold())
        title_matches = bool(title) and f' {" ".join(title)} ' in query_phrase
        title_bonus = (4 if len(title) > 1 else 1) if title_matches else 0
        counts = Counter(WORDS.findall(hit.payload['text'].casefold()))
        overlap = sum(log1p(counts[term]) for term in sorted(query_terms))
        name = ' '.join(title)
        alias_bonus = 0.035 if name in aliases else 0
        recipe_bonus = 0
        if _is_craft_target(name, craft_target):
            # Bonus applies only when the item is the recipe output, not an ingredient.
            if any(_normalize_name(output) == name for output in RECIPE_OUTPUT.findall(hit.payload['text'])):
                recipe_bonus = 0.06
        return hit.score + 0.006 * (title_bonus + overlap) + alias_bonus + recipe_bonus

    return sorted(hits, key=rank_score, reverse=True)


class WikiRetriever:
    """Хранить одно подключение к базе и одну загруженную модель."""

    def __init__(self, settings: Settings):
        if settings['EMBEDDING_MODEL'] != 'intfloat/multilingual-e5-large' or settings['VECTOR_SIZE'] != 1024:
            raise ProjectError('CONFIGURATION', 'Для этой базы нужны multilingual E5 large и VECTOR_SIZE=1024.')
        if not Path(settings['QDRANT_PATH']).is_dir():
            raise ProjectError('DATABASE_NOT_READY', 'База Qdrant не найдена. Сначала выполните индексацию.')

        self.collection = settings['COLLECTION_NAME']
        self.client = None
        try:
            self.client = QdrantClient(path=settings['QDRANT_PATH'])
            if not self.client.collection_exists(self.collection):
                raise ProjectError('DATABASE_NOT_READY', 'Коллекция Qdrant не найдена.')
            params = self.client.get_collection(self.collection).config.params.vectors
            if not isinstance(params, models.VectorParams) or params.size != 1024 or params.distance != models.Distance.COSINE:
                raise ProjectError('DATABASE_NOT_READY', 'Нужна переиндексация: ожидаются векторы 1024 и метрика Cosine.')
            if self.client.count(self.collection, exact=True).count == 0:
                raise ProjectError('DATABASE_NOT_READY', 'Коллекция Qdrant пуста. Выполните индексацию.')
            # В контейнере используем настроенный кэш, локально — уже скачанные веса.
            self.model = TextEmbedding(
                model_name=settings['EMBEDDING_MODEL'],
                cache_dir=os.getenv('FASTEMBED_CACHE_PATH') or str(ROOT / 'data' / 'models'),
                threads=4,
            )
        except Exception as error:
            self.close()
            if isinstance(error, ProjectError):
                raise
            raise ProjectError('DATABASE_NOT_READY', 'Не удалось открыть базу или загрузить модель поиска.') from error

    def search(self, query: str, limit: int = 4, *, rerank: bool = True,
               item_hints: bool = True) -> list[SearchHit]:
        """Найти чанки во всех разделах и привести их к контракту SearchHit.

        Args:
            query: Самостоятельный поисковый вопрос без служебного префикса.
            limit: Максимальное количество результатов.
            rerank: Учитывать совпадения слов. Отключается для сравнения с E5.
            item_hints: Учитывать синонимы и выход рецепта при переранжировании.
        """
        if not isinstance(query, str) or not query.strip():
            raise ProjectError('INVALID_INPUT', 'Поисковый запрос не может быть пустым.')
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ProjectError('INVALID_INPUT', 'Лимит поиска должен быть положительным целым числом.')
        try:
            # Документы индексируются с passage:, вопросы — с query:.
            aliases, craft_target = _item_hints(query) if rerank and item_hints else ((), '')
            embedding_query = f"{query.strip()} ({', '.join(aliases)})" if aliases else query.strip()
            vector = next(iter(self.model.embed(['query: ' + embedding_query]))).tolist()
            hits = self.client.query_points(
                collection_name=self.collection, query=vector,
                limit=max(limit, RERANK_CANDIDATES) if rerank else limit,
                with_payload=True,
            ).points
            if rerank:
                hits = _rerank(query, hits, aliases, craft_target)[:limit]
            # score остаётся исходной оценкой Cosine для каждого чанка.
            return [{
                'chunk_id': str(hit.id),
                'text': hit.payload['text'],
                'title': hit.payload['title'],
                'section': hit.payload['section'],
                'url': hit.payload.get('section_url') or hit.payload['url'],
                'game_variant': hit.payload.get('game_variant'),
                'score': float(hit.score),
            } for hit in hits]
        except Exception as error:
            raise ProjectError('RETRIEVAL_ERROR', 'Не удалось выполнить поиск в Qdrant.') from error

    def close(self):
        """Освободить блокировку локальной базы после завершения работы."""
        if self.client is not None:
            self.client.close()
            self.client = None


def create_retriever(settings: Settings) -> WikiRetriever:
    """Создать retriever, совместимый с src.rag.service.answer."""
    return WikiRetriever(settings)
