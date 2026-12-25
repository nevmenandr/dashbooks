import os
import re
import time
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from db import (init_db, init_progress, set_progress,
                insert_chunk, delete_file_chunks)

# ========== Конфигурация ==========
LIBRARY_PATH = "./root"
MODEL_NAME = "deepvk/USER2-base"
MAX_CHARS = 1500
PREVIEW_LEN = 200

ENCODINGS = ["utf-8", "utf-8-sig", "cp1251", "koi8-r", "cp866"]


# ========== Чтение с фолбэком по кодировкам ==========
def read_text_safe(path):
    for enc in ENCODINGS:
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, LookupError):
            continue
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", errors="replace")
    except Exception:
        return None


# ========== Сбор файлов ==========
def collect_txt_files(root):
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            if f.endswith(".txt"):
                paths.append(os.path.join(dirpath, f))
    return sorted(paths)


# ========== Разбиение на фрагменты ==========
def split_into_chunks(text, max_chars=MAX_CHARS):
    chunks = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buffer = ""
            for sent in sentences:
                if len(buffer) + len(sent) + 1 > max_chars and buffer:
                    chunks.append(buffer.strip())
                    buffer = sent
                else:
                    buffer = buffer + " " + sent if buffer else sent
            if buffer.strip():
                chunks.append(buffer.strip())

    return chunks


# ========== Основной процесс ==========
def main():
    conn = init_db()
    init_progress(conn)

    # существующие файлы и их mtime
    existing = {}
    for fp, mt in conn.execute(
        "SELECT file_path, MAX(mtime) FROM chunks GROUP BY file_path"
    ).fetchall():
        existing[fp] = mt

    all_files = collect_txt_files(LIBRARY_PATH)
    print(f"Файлов в library: {len(all_files)}")

    # определить, что изменилось
    to_process = []
    for p in all_files:
        mt = os.path.getmtime(p)
        if p not in existing or mt > existing[p] + 1e-6:
            to_process.append((p, mt))

    # удалить записи для исчезнувших файлов
    current = set(all_files)
    for fp in list(existing.keys()):
        if fp not in current:
            delete_file_chunks(conn, fp)
            print(f"Удалён из индекса: {fp}")

    if not to_process:
        print("Нет изменений.")
        return

    total = len(to_process)
    print(f"К обработке: {total} файлов")
    print("Загрузка локальной модели...")
    model = SentenceTransformer(MODEL_NAME)

    started_at = time.time()
    set_progress(conn, total, 0, started_at)

    skipped = 0
    for i, (path, mt) in enumerate(
            tqdm(to_process, desc="Файлы", unit="file"), 1):
        text = read_text_safe(path)
        if not text or not text.strip():
            skipped += 1
            set_progress(conn, total, i, started_at)
            continue

        chunks = split_into_chunks(text.strip())
        if not chunks:
            skipped += 1
            set_progress(conn, total, i, started_at)
            continue

        # удалить старые фрагменты файла (если был изменён)
        delete_file_chunks(conn, path)

        file_name = os.path.basename(path)
        for idx, ch in enumerate(chunks):
            vec = model.encode([ch], prompt_name="search_document", normalize_embeddings=True)[0]
            insert_chunk(
                conn, path, file_name, idx, ch,
                ch[:PREVIEW_LEN].replace("\n", " "), len(ch),
                mt, vec, time.time()
            )

        set_progress(conn, total, i, started_at)

    n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(f"\nГотово. Всего фрагментов в базе: {n}")
    if skipped:
        print(f"Пропущено пустых/нечитаемых файлов: {skipped}")


if __name__ == "__main__":
    main()
