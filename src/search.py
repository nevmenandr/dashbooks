import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from db import init_db, load_all

# ========== Конфигурация ==========
INDEX_DIR = "./index"
TOP_K = 5
MIN_SCORE = 0.0          # порог: ниже — не показывать (например, 0.5)
SHOW_REL_PATH = True     # показывать относительный путь вместо абсолютного


# ========== Загрузка индекса ==========
def load_index():
    emb_path = os.path.join(INDEX_DIR, "embeddings.npy")
    files_path = os.path.join(INDEX_DIR, "files.json")
    meta_path = os.path.join(INDEX_DIR, "meta.json")

    if not os.path.exists(emb_path):
        raise FileNotFoundError(
            f"Индекс не найден в {INDEX_DIR}. Сначала запустите build_index.py"
        )

    embeddings = np.load(emb_path)
    with open(files_path, "r", encoding="utf-8") as f:
        files_meta = json.load(f)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return embeddings, files_meta, meta


# ========== Поиск ==========
def find_neighbors(query, model, embeddings, files_meta, top_k=TOP_K):
    query_vec = model.encode([query], normalize_embeddings=True)[0]
    scores = embeddings @ query_vec          # косинусное сходство
    order = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in order:
        score = float(scores[idx])
        if score < MIN_SCORE:
            continue
        m = files_meta[idx]
        results.append({
            "file_path": m["file_path"],
            "file_name": m["file_name"],
            "chunk_index": m["chunk_index"],
            "score": score,
            "preview": m["preview"],
        })
    return results


# ========== Форматирование вывода ==========
def format_path(file_path):
    if SHOW_REL_PATH:
        try:
            return os.path.relpath(file_path, start=os.getcwd())
        except ValueError:
            return file_path
    return file_path


def print_results(hits):
    print(f"\nБлижайшие {len(hits)} фрагментов:")
    for i, h in enumerate(hits, 1):
        print(f"  {i}. [{h['score']:.4f}] {h['file_name']}  "
              f"(фрагмент #{h['chunk_index']})")
        print(f"      путь: {format_path(h['file_path'])}")
        print(f"      {h['preview']}...")


# ========== Основной цикл ==========
def main():
    conn = init_db()
    embeddings, files_meta = load_all(conn)
    print(f"Загружено: {len(files_meta)} фрагментов")
    model = SentenceTransformer("BAAI/bge-micro-v2")
    while True:
        q = input("\nВведите запрос (Enter — выход): ").strip()
        if not q:
            break
        qv = model.encode([q], normalize_embeddings=True)[0]
        scores = embeddings @ qv
        order = np.argsort(scores)[::-1][:5]
        for i in order:
            if scores[i] < 0.0:
                continue
            m = files_meta[i]
            print(f"[{scores[i]:.4f}] {m['file_name']} #{m['chunk_index']}")
            print(f"   {m['file_path']}")
            print(f"   {m['preview']}...")


if __name__ == "__main__":
    main()