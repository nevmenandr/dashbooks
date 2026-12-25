import os
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from db import init_db, load_all

# ========== Конфигурация ==========
DB_PATH = "./index.db"
MODEL_NAME = "deepvk/USER2-base"
TOP_K = 5
MIN_SCORE = 0.0


# ========== Загрузка индекса из SQLite ==========
def load_index():
    conn = init_db(DB_PATH)
    embeddings, files_meta = load_all(conn)
    if not files_meta:
        raise RuntimeError(
            "Индекс пуст. Сначала запустите build_index.py"
        )
    return embeddings, files_meta


# ========== Поиск ==========
def find_neighbors(query, model, embeddings, files_meta, top_k=TOP_K):
    query_vec = model.encode(
        [query],
        prompt_name="search_query",
        normalize_embeddings=True,
    )[0]
    scores = embeddings @ query_vec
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


# ========== Вывод ==========
def print_results(hits):
    print(f"\nБлижайшие {len(hits)} фрагментов:")
    for i, h in enumerate(hits, 1):
        print(f"  {i}. [{h['score']:.4f}] {h['file_name']}  "
              f"(фрагмент #{h['chunk_index']})")
        print(f"      путь: {h['file_path']}")
        print(f"      {h['preview']}...")


# ========== Основной цикл ==========
def main():
    embeddings, files_meta = load_index()
    print(f"Индекс загружен: {len(files_meta)} фрагментов, "
          f"размерность {embeddings.shape[1]}, модель {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    while True:
        q = input("\nВведите запрос (Enter — выход): ").strip()
        if not q:
            break

        hits = find_neighbors(q, model, embeddings, files_meta)
        if not hits:
            print("Ничего не найдено (порог MIN_SCORE слишком высокий?)")
            continue

        print_results(hits)


if __name__ == "__main__":
    main()
