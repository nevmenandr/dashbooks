import sqlite3
import time
import numpy as np

DB_PATH = "./index.db"


def init_db(path=DB_PATH):
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT NOT NULL,
            file_name TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            preview TEXT NOT NULL,
            length INTEGER NOT NULL,
            mtime REAL NOT NULL,
            embedding BLOB NOT NULL,
            created_at REAL NOT NULL,
            UNIQUE(file_path, chunk_index)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_file ON chunks(file_path)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS progress (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            total_files INTEGER NOT NULL,
            processed_files INTEGER NOT NULL,
            started_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
    """)
    conn.commit()
    return conn


# ========== Векторы ==========
def pack_vec(v):
    return np.asarray(v, dtype=np.float32).tobytes()


def unpack_vec(blob):
    return np.frombuffer(blob, dtype=np.float32)


# ========== Чанки ==========
def delete_file_chunks(conn, file_path):
    conn.execute("DELETE FROM chunks WHERE file_path = ?", (file_path,))
    conn.commit()


def insert_chunk(conn, file_path, file_name, chunk_index, text, preview,
                 length, mtime, embedding, created_at):
    conn.execute("""
        INSERT OR REPLACE INTO chunks
        (file_path, file_name, chunk_index, text, preview, length, mtime,
         embedding, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (file_path, file_name, chunk_index, text, preview, length, mtime,
          pack_vec(embedding), created_at))
    conn.commit()


def load_all(conn):
    rows = conn.execute("""
        SELECT file_path, file_name, chunk_index, preview, length, embedding
        FROM chunks ORDER BY id
    """).fetchall()
    files_meta = []
    vecs = []
    for r in rows:
        files_meta.append({
            "file_path": r[0],
            "file_name": r[1],
            "chunk_index": r[2],
            "preview": r[3],
            "length": r[4],
        })
        vecs.append(unpack_vec(r[5]))
    embeddings = np.vstack(vecs) if vecs else np.zeros((0, 0), dtype=np.float32)
    return embeddings, files_meta


# ========== Прогресс индексации ==========
def init_progress(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS progress (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            total_files INTEGER NOT NULL,
            processed_files INTEGER NOT NULL,
            started_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
    """)
    conn.commit()


def set_progress(conn, total_files, processed_files, started_at):
    conn.execute("""
        INSERT INTO progress (id, total_files, processed_files, started_at, updated_at)
        VALUES (1, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            total_files = excluded.total_files,
            processed_files = excluded.processed_files,
            started_at = excluded.started_at,
            updated_at = excluded.updated_at
    """, (total_files, processed_files, started_at, time.time()))
    conn.commit()


def get_progress(conn):
    row = conn.execute(
        "SELECT total_files, processed_files, started_at, updated_at "
        "FROM progress WHERE id = 1"
    ).fetchone()
    if not row:
        return None
    return {
        "total_files": row[0],
        "processed_files": row[1],
        "started_at": row[2],
        "updated_at": row[3],
    }
