import os
import re
import time
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from db import init_db, insert_chunk, delete_file_chunks

LIBRARY_PATH = "./root"
MODEL_NAME = "BAAI/bge-micro-v2"
MAX_CHARS = 1500
PREVIEW_LEN = 200
ENCODINGS = ["utf-8", "utf-8-sig", "cp1251", "koi8-r", "cp866"]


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


def collect_txt_files(root):
    out = []
    for dp, _, fns in os.walk(root):
        for f in fns:
            if f.endswith(".txt"):
                out.append(os.path.join(dp, f))
    return sorted(out)


def split_into_chunks(text, max_chars=MAX_CHARS):
    chunks = []
    for para in [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]:
        if len(para) <= max_chars:
            chunks.append(para)
        else:
            buf = ""
            for sent in re.split(r"(?<=[.!?])\s+", para):
                if len(buf) + len(sent) + 1 > max_chars and buf:
                    chunks.append(buf.strip())
                    buf = sent
                else:
                    buf = buf + " " + sent if buf else sent
            if buf.strip():
                chunks.append(buf.strip())
    return chunks


def main():
    conn = init_db()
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

    print(f"К обработке: {len(to_process)} файлов")
    print("Загрузка локальной модели...")
    model = SentenceTransformer(MODEL_NAME)

    for path, mt in tqdm(to_process, desc="Файлы", unit="file"):
        text = read_text_safe(path)
        if not text or not text.strip():
            continue
        chunks = split_into_chunks(text.strip())
        if not chunks:
            continue

        # удалить старые фрагменты файла (если был изменён)
        delete_file_chunks(conn, path)

        file_name = os.path.basename(path)
        for idx, ch in enumerate(chunks):
            vec = model.encode([ch], normalize_embeddings=True)[0]
            insert_chunk(
                conn, path, file_name, idx, ch,
                ch[:PREVIEW_LEN].replace("\n", " "), len(ch),
                mt, vec, time.time()
            )
        # прогресс по файлу — после каждого файла всё уже в БД

    n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(f"Готово. Всего фрагментов в базе: {n}")


if __name__ == "__main__":
    main()