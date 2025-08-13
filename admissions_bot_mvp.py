from __future__ import annotations

import argparse
import dataclasses
import html
import io
import json
import os
import re
import string
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Optional

import numpy as np
import requests
from bs4 import BeautifulSoup
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from joblib import dump, load
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage


# =============================
# Модели данных
# =============================
@dataclass
class Document:
    source_url: str
    doc_id: str
    text: str


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str


# =============================
# Утилиты
# =============================
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0 Safari/537.36"
)

REQUEST_TIMEOUT = 15  # seconds
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
MIN_RELEVANCE = 0.09  # порог релевантности вопроса к корпусу
TOP_K = 5

# LLM настройки
LLM_MODEL_DEFAULT = "mistral-nemo:12b"
LLM_MAX_CONTEXT_CHARS = 8000


def make_work_dirs(work_dir: Path) -> Dict[str, Path]:
    raw_dir = work_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    return {"raw_dir": raw_dir}


def safe_filename(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name)
    return name[:120]


def fetch_url(url: str) -> Tuple[str, Optional[bytes], str]:
    """Скачать страницу. Вернуть (text, binary, final_url). Если это PDF — text пустой, binary содержит данные.
    """
    headers = {"User-Agent": USER_AGENT}
    with requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT, allow_redirects=True) as r:
        r.raise_for_status()
        content_type = r.headers.get("Content-Type", "").lower()
        final_url = r.url
        if "application/pdf" in content_type or final_url.lower().endswith(".pdf"):
            return "", r.content, final_url
        # HTML или текст
        content = r.content
        try:
            text = content.decode(r.encoding or "utf-8", errors="ignore")
        except Exception:
            text = content.decode("utf-8", errors="ignore")
        return text, None, final_url


def extract_pdf_links(html_text: str, base_url: str) -> List[str]:
    soup = BeautifulSoup(html_text, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.lower().endswith(".pdf"):
            links.append(requests.compat.urljoin(base_url, href))
        # эвристика: ссылки, в тексте которых встречается 'учеб', 'plan', 'curriculum'
        elif any(k in href.lower() for k in ["ucheb", "учеб", "plan", "curriculum", "planov"]):
            links.append(requests.compat.urljoin(base_url, href))
    # Удаляем дубликаты, сохраняем порядок
    seen = set()
    uniq = []
    for u in links:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq


def pdf_bytes_to_text(data: bytes) -> str:
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n\n".join(pages)


def html_to_text(html_text: str) -> str:
    soup = BeautifulSoup(html_text, "html.parser")
    # Удаляем скрипты/стили
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(" ")
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    # по предложениям, но с fallback по символам
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    if sum(len(s) for s in sentences) < 0.7 * len(text):
        # странное разбиение — просто по окнам
        chunks = []
        i = 0
        while i < len(text):
            chunks.append(text[i : i + chunk_size])
            i += chunk_size - overlap
        return [c.strip() for c in chunks if c.strip()]

    # собираем окна из предложений
    chunks, buf = [], []
    cur_len = 0
    for sent in sentences:
        if cur_len + len(sent) + 1 <= chunk_size:
            buf.append(sent)
            cur_len += len(sent) + 1
        else:
            chunks.append(" ".join(buf).strip())
            # overlap по предложениям
            while buf and cur_len > overlap:
                popped = buf.pop(0)
                cur_len -= len(popped) + 1
            buf.append(sent)
            cur_len += len(sent) + 1
    if buf:
        chunks.append(" ".join(buf).strip())
    return [c for c in chunks if len(c) > 30]


# =============================
# Индексация
# =============================

def crawl_and_build(work_dir: Path, program_urls: List[str]) -> None:
    paths = make_work_dirs(work_dir)
    raw_dir = paths["raw_dir"]

    documents: List[Document] = []
    for idx, url in enumerate(program_urls, start=1):
        print(f"[crawl] {idx}/{len(program_urls)}: {url}")
        try:
            html_text, pdf_data, final_url = fetch_url(url)
        except Exception as e:
            print(f"  ! error fetching {url}: {e}")
            continue

        # Если это PDF — сохраняем и извлекаем текст
        if pdf_data is not None:
            pdf_path = raw_dir / f"{safe_filename(Path(final_url).name) or f'doc_{idx}.pdf'}"
            pdf_path.write_bytes(pdf_data)
            try:
                text = pdf_bytes_to_text(pdf_data)
            except Exception as e:
                print(f"  ! pdf extract failed: {e}")
                text = ""
            documents.append(Document(source_url=final_url, doc_id=f"doc_{idx}", text=text))
            continue

        # HTML: сохраняем и ищем PDF внутри
        html_path = raw_dir / f"{safe_filename(Path(final_url).name) or f'page_{idx}'}.html"
        html_path.write_text(html_text, encoding="utf-8")

        # основной текст страницы
        page_text = html_to_text(html_text)
        documents.append(Document(source_url=final_url, doc_id=f"doc_{idx}", text=page_text))

        # ищем и качаем PDF учебных планов
        pdf_links = extract_pdf_links(html_text, final_url)
        for j, purl in enumerate(pdf_links, start=1):
            try:
                _, pdata, pfinal = fetch_url(purl)
            except Exception as e:
                print(f"  ! pdf fetch failed {purl}: {e}")
                continue
            if pdata is None:
                continue
            p_name = safe_filename(Path(pfinal).name) or f"plan_{idx}_{j}.pdf"
            p_path = raw_dir / p_name
            p_path.write_bytes(pdata)
            try:
                p_text = pdf_bytes_to_text(pdata)
            except Exception as e:
                print(f"  ! pdf extract failed {purl}: {e}")
                p_text = ""
            documents.append(Document(source_url=pfinal, doc_id=f"doc_{idx}_pdf_{j}", text=p_text))

    # сохраняем корпус
    corpus_path = work_dir / "corpus.jsonl"
    with corpus_path.open("w", encoding="utf-8") as f:
        for d in documents:
            f.write(json.dumps(dataclasses.asdict(d), ensure_ascii=False) + "\n")
    print(f"[ok] corpus saved: {corpus_path} ({len(documents)} docs)")

    # чанкование
    chunks: List[Chunk] = []
    for d in documents:
        if not d.text:
            continue
        for k, t in enumerate(split_into_chunks(d.text), start=0):
            chunks.append(Chunk(doc_id=d.doc_id, chunk_id=k, text=t))
    print(f"[ok] chunks: {len(chunks)}")

    # TF-IDF
    texts = [c.text for c in chunks] or ["пусто"]
    vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)

    index = {
        "vectorizer": vectorizer,
        "matrix": matrix,
        "chunks": chunks,
    }
    index_path = work_dir / "index.pkl"
    dump(index, index_path)
    print(f"[ok] index saved: {index_path}")


# =============================
# Q&A
# =============================

def load_index(work_dir: Path) -> Dict:
    index_path = work_dir / "index.pkl"
    if not index_path.exists():
        raise FileNotFoundError(f"index not found: {index_path}. Сначала запустите crawl.")
    return load(index_path)


def answer_question(index: Dict, question: str, top_k: int = TOP_K, min_rel: float = MIN_RELEVANCE) -> Tuple[str, float, List[Tuple[float, Chunk]]]:
    vectorizer: TfidfVectorizer = index["vectorizer"]
    matrix = index["matrix"]
    chunks: List[Chunk] = index["chunks"]

    q_vec = vectorizer.transform([question])
    sims = cosine_similarity(q_vec, matrix)[0]
    order = np.argsort(-sims)
    ranked: List[Tuple[float, Chunk]] = [(float(sims[i]), chunks[i]) for i in order[:top_k]]

    best_score = float(sims[order[0]]) if len(order) else 0.0
    if best_score < min_rel:
        return ("Вопрос не относится к содержимому учебных планов этих программ. Сформулируй вопрос про дисциплины, модули, сроки, форматы обучения и т.п.", best_score, ranked)

    # Генерация ответа: просто конкатенация релевантных фрагментов (экстрактивно)
    parts = []
    for score, ch in ranked:
        parts.append(f"[релевантность: {score:.2f}] {ch.text}")
    answer = "\n\n".join(parts)
    return answer, best_score, ranked


# =============================
# LLM чат (LangChain + Ollama)
# =============================

def build_llm_context(index: Dict, question: str, top_k: int = TOP_K, min_rel: float = MIN_RELEVANCE, max_chars: int = LLM_MAX_CONTEXT_CHARS) -> Tuple[str, float, List[Tuple[float, Chunk]]]:
    vectorizer: TfidfVectorizer = index["vectorizer"]
    matrix = index["matrix"]
    chunks: List[Chunk] = index["chunks"]

    q_vec = vectorizer.transform([question])
    sims = cosine_similarity(q_vec, matrix)[0]
    order = np.argsort(-sims)
    ranked: List[Tuple[float, Chunk]] = [(float(sims[i]), chunks[i]) for i in order[:top_k]]
    best_score = float(sims[order[0]]) if len(order) else 0.0

    # собираем контекст для LLM
    context_blocks: List[str] = []
    total = 0
    for score, ch in ranked:
        text = ch.text.strip()
        if len(text) > 1200:
            text = text[:1200] + "…"
        block = f"[score={score:.2f} doc={ch.doc_id}#{ch.chunk_id}]{text}"
        if total + len(block) > max_chars:
            break
        context_blocks.append(block)
        total += len(block)
    context = "".join(context_blocks)
    return context, best_score, ranked


def llm_answer(index: Dict, question: str, model: str = LLM_MODEL_DEFAULT, base_url: Optional[str] = None, temperature: float = 0.0, top_k: int = TOP_K, min_rel: float = MIN_RELEVANCE) -> str:
    context, best_score, ranked = build_llm_context(index, question, top_k=top_k, min_rel=min_rel)
    if best_score < min_rel:
        return "Вопрос не относится к содержимому учебных планов. Спроси про дисциплины, модули, сроки, кредиты и т.п."

    llm = ChatOllama(model=model, base_url=base_url, temperature=temperature)
    system_prompt = (
        "Ты — ассистент абитуриента. Отвечай строго на основе предоставленного контекста. "
        "Если в контексте нет ответа — честно скажи, что информации нет. "
        "Отвечай кратко и по делу, на русском."
    )
    user_prompt = f"Контекст:\n{context}\nВопрос:\n{question}\nОтветь только по контексту."

    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    result = llm.invoke(messages)
    try:
        text = result.content
    except Exception:
        text = str(result)

    sources = "".join([f"- {ch.doc_id}#{ch.chunk_id} (score={s:.2f})" for s, ch in ranked])
    return f"{text}\nИсточники:\n{sources}"


def cmd_llm_chat(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    index = load_index(work_dir)
    model = args.model
    base_url = args.base_url if args.base_url else None
    temperature = float(args.temperature)
    print(f"LLM={model}; base_url={base_url or 'default'}; top_k={args.ctx_top_k}; min_rel={args.min_rel}")
    try:
        while True:
            q = input("Вопрос> ").strip()
            if not q:
                continue
            ans = llm_answer(index, q, model=model, base_url=base_url, temperature=temperature, top_k=args.ctx_top_k, min_rel=args.min_rel)
            print("\n" + ans)
    except KeyboardInterrupt:
        print("\nВыход.")


# =============================
# Рекомендации элективов
# =============================
COURSE_LINE_RE = re.compile(
    r"^(?:[•\-\d]{0,3}[\.)]?\s*)?([A-Za-zА-Яа-я0-9][^:]{4,120})$"
)


def extract_course_candidates(text: str) -> List[str]:
    lines = [l.strip() for l in text.splitlines()]
    candidates = []
    for line in lines:
        if len(line) < 6 or len(line) > 140:
            continue
        if any(tok in line.lower() for tok in [
            "учебный план", "аннотация", "семестр", "часы", "зачёт", "экзамен", "ects", "кредит",
        ]):
            continue
        m = COURSE_LINE_RE.match(line)
        if not m:
            continue
        candidate = m.group(1).strip()
        # эвристика: отфильтровать явные предложения
        if sum(ch.isupper() for ch in candidate if ch.isalpha()) > 0 and " " in candidate:
            candidates.append(candidate)
    # uniq сохраняем порядок
    seen, uniq = set(), []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq[:1000]


def build_course_catalog(index: Dict) -> List[str]:
    chunks: List[Chunk] = index["chunks"]
    catalog: List[str] = []
    for ch in chunks:
        for name in extract_course_candidates(ch.text):
            catalog.append(name)
    # uniq by lowercase
    seen, uniq = set(), []
    for c in catalog:
        key = c.lower()
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq


def recommend_courses(index: Dict, interests_text: str, top_n: int = 10) -> List[Tuple[float, str]]:
    catalog = build_course_catalog(index)
    if not catalog:
        return []
    vectorizer: TfidfVectorizer = index["vectorizer"]
    # Векторизуем каталожные названия тем же словарём (подходит для простого MVP)
    cat_vecs = vectorizer.transform(catalog)
    q_vec = vectorizer.transform([interests_text])
    sims = cosine_similarity(q_vec, cat_vecs)[0]
    order = np.argsort(-sims)[:top_n]
    return [(float(sims[i]), catalog[i]) for i in order]


# =============================
# CLI
# =============================

def cmd_crawl(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    program_urls = args.program_urls
    if not program_urls:
        print("Нужно передать хотя бы один URL программы --program-urls")
        sys.exit(2)
    crawl_and_build(work_dir, program_urls)


def cmd_chat(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    index = load_index(work_dir)
    print("Готово. Задавай вопросы по учебным планам. Выход: Ctrl+C")
    try:
        while True:
            q = input("\nВопрос> ").strip()
            if not q:
                continue
            ans, score, ranked = answer_question(index, q)
            print(f"\n[score={score:.2f}] \n{ans}")
    except KeyboardInterrupt:
        print("\nВыход.")


def cmd_recommend(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    index = load_index(work_dir)
    interests_text = args.interests.strip()
    if not interests_text:
        print("Передай интересы строкой: --interests 'cv, nlp, product'")
        sys.exit(2)
    recs = recommend_courses(index, interests_text, top_n=args.top_n)
    if not recs:
        print("Не удалось извлечь список дисциплин из планов. Попробуй задать вопросы в режиме chat.")
        return
    print("Рекомендованные дисциплины:")
    for score, name in recs:
        print(f"  [{score:.2f}] {name}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MVP чат-бот для учебных планов")
    p.add_argument("command", choices=["crawl", "chat", "recommend", "llm_chat"], help="Режим работы")
    p.add_argument("--work-dir", default="data", help="Каталог для артефактов")
    p.add_argument("--program-urls", nargs="*", default=[], help="URL страниц программ")
    p.add_argument("--interests", default="", help="Интересы абитуриента (строка)")
    p.add_argument("--top-n", type=int, default=10, help="Число рекомендаций")
    # LLM-параметры (используются в режиме llm_chat)
    p.add_argument("--model", default=LLM_MODEL_DEFAULT, help="Имя модели Ollama (напр., llama3)")
    p.add_argument("--base-url", default=None, help="База Ollama, напр. http://localhost:11434")
    p.add_argument("--temperature", type=float, default=0.0, help="Температура генерации LLM")
    p.add_argument("--ctx-top-k", type=int, default=TOP_K, help="Сколько чанков давать в контекст")
    p.add_argument("--min-rel", type=float, default=MIN_RELEVANCE, help="Порог релевантности вопроса")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.command == "crawl":
        cmd_crawl(args)
    elif args.command == "chat":
        cmd_chat(args)
    elif args.command == "recommend":
        cmd_recommend(args)
    elif args.command == "llm_chat":
        cmd_llm_chat(args)
    else:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
