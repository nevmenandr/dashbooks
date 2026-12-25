import os
import json
import time
import random
import urllib.request
import numpy as np
from collections import Counter, defaultdict
from db import init_db, load_all, get_progress

# ========== Конфигурация ==========
DB_PATH = "./index.db"
SITE_DIR = "./dashbooks"
VENDOR_DIR = os.path.join(SITE_DIR, "vendor")
CHARTJS_URL = "https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"
CHARTJS_LOCAL = os.path.join(VENDOR_DIR, "chart.umd.min.js")

MODEL_NAME = "TaylorAI/bge-micro-v2"
MAX_CHARS = 1500
TOP_FILES = 15
HEATMAP_N = 30
PCA_SAMPLE = 400
PCA_LABEL_EVERY = 8
HEATMAP_LABEL_EVERY = 3
PAIR_SAMPLE = 200
PAIR_TOP_K = 10


def fmt_duration(seconds):
    if seconds is None:
        return "—"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h:
        parts.append(f"{h} ч")
    if m:
        parts.append(f"{m} мин")
    parts.append(f"{s} с")
    return " ".join(parts)


def ensure_chartjs():
    os.makedirs(VENDOR_DIR, exist_ok=True)
    if not os.path.exists(CHARTJS_LOCAL):
        print("Скачивание Chart.js...")
        urllib.request.urlretrieve(CHARTJS_URL, CHARTJS_LOCAL)
    return CHARTJS_LOCAL


def load_index():
    conn = init_db(DB_PATH)
    embeddings, files_meta = load_all(conn)
    meta = {
        "model": MODEL_NAME,
        "dim": int(embeddings.shape[1]) if embeddings.size else 0,
        "chunk_count": len(files_meta),
        "file_count": len({m["file_path"] for m in files_meta}),
        "max_chars": MAX_CHARS,
    }
    return embeddings, files_meta, meta, conn


def get_index_progress(conn):
    p = get_progress(conn)
    if not p:
        return None
    now = time.time()
    elapsed = now - p["started_at"]
    done = p["processed_files"]
    total = p["total_files"]
    rate = done / elapsed if elapsed > 0 and done > 0 else 0
    remaining = (total - done) / rate if rate > 0 else None
    return {
        "elapsed": elapsed,
        "done": done,
        "total": total,
        "rate": rate,
        "remaining": remaining,
        "updated_at": p["updated_at"],
    }


def pca_2d(vectors):
    centered = vectors - vectors.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    return (U[:, :2] * S[:2]).astype(float)


def find_example_pairs(embeddings, files_meta, n_sample=PAIR_SAMPLE,
                       top_k=PAIR_TOP_K):
    total = len(files_meta)
    if total < 2:
        return {"close": [], "far": []}

    random.seed(42)
    idx = random.sample(range(total), min(n_sample, total))
    vecs = embeddings[idx]
    sim = vecs @ vecs.T

    pairs = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            pairs.append((float(sim[a, b]), i, j))

    pairs.sort(key=lambda x: x[0], reverse=True)
    close = pairs[:top_k]
    far = pairs[-top_k:][::-1]

    def pack(p):
        score, i, j = p
        return {
            "score": score,
            "a": {
                "file_name": files_meta[i]["file_name"],
                "file_path": files_meta[i]["file_path"],
                "chunk_index": files_meta[i]["chunk_index"],
                "preview": files_meta[i]["preview"],
            },
            "b": {
                "file_name": files_meta[j]["file_name"],
                "file_path": files_meta[j]["file_path"],
                "chunk_index": files_meta[j]["chunk_index"],
                "preview": files_meta[j]["preview"],
            },
        }

    return {
        "close": [pack(p) for p in close],
        "far": [pack(p) for p in far],
    }


def build_stats(embeddings, files_meta, meta):
    by_file = defaultdict(list)
    for i, m in enumerate(files_meta):
        by_file[m["file_path"]].append(i)

    chunk_lengths = [m.get("length", len(m["preview"])) for m in files_meta]

    folder_counter = Counter()
    for m in files_meta:
        parts = m["file_path"].replace("\\", "/").split("/")
        folder = parts[1] if len(parts) > 2 else "(корень)"
        folder_counter[folder] += 1

    file_chunk_counts = sorted(
        ((p, len(idxs)) for p, idxs in by_file.items()),
        key=lambda x: x[1], reverse=True
    )[:TOP_FILES]

    scatter = []
    for p, idxs in by_file.items():
        lengths = [files_meta[i].get("length", len(files_meta[i]["preview"]))
                   for i in idxs]
        scatter.append({
            "file": os.path.basename(p),
            "path": p,
            "chunks": len(idxs),
            "avg_len": sum(lengths) / len(lengths) if lengths else 0,
        })

    n = min(HEATMAP_N, len(files_meta))
    hm_idx = sorted(random.sample(range(len(files_meta)), n)) if n else []
    if hm_idx:
        hm_vecs = embeddings[hm_idx]
        hm_sim = (hm_vecs @ hm_vecs.T).tolist()
        hm_labels = [os.path.basename(files_meta[i]["file_path"])
                     for i in hm_idx]
    else:
        hm_sim, hm_labels = [], []

    if len(files_meta) > PCA_SAMPLE:
        pca_idx = random.sample(range(len(files_meta)), PCA_SAMPLE)
    else:
        pca_idx = list(range(len(files_meta)))

    if pca_idx and embeddings.size:
        coords = pca_2d(embeddings[pca_idx])
    else:
        coords = np.zeros((0, 2))

    folders = []
    for i in pca_idx:
        parts = files_meta[i]["file_path"].replace("\\", "/").split("/")
        folders.append(parts[1] if len(parts) > 2 else "(корень)")

    unique_folders = sorted(set(folders))
    palette = ["#58a6ff", "#3fb950", "#d29922", "#f85149", "#a371f7",
               "#39c5cf", "#db6d28", "#ec8cb4", "#7ee787", "#ffa657"]
    folder_color = {f: palette[i % len(palette)]
                    for i, f in enumerate(unique_folders)}

    pca_points = []
    for k, i in enumerate(pca_idx):
        pca_points.append({
            "x": float(coords[k, 0]),
            "y": float(coords[k, 1]),
            "label": os.path.basename(files_meta[i]["file_path"]),
            "folder": folders[k],
            "color": folder_color[folders[k]],
        })

    pairs = find_example_pairs(embeddings, files_meta)

    return {
        "meta": meta,
        "chunk_lengths": chunk_lengths,
        "folder_dist": dict(folder_counter),
        "top_files": [{"path": p, "chunks": c} for p, c in file_chunk_counts],
        "scatter": scatter,
        "pairs": pairs,
        "file_count": len(by_file),
        "chunk_count": len(files_meta),
        "heatmap": {"labels": hm_labels, "sim": hm_sim},
        "pca": {"points": pca_points, "folders": unique_folders},
    }


def render_pair(pair, kind):
    a, b = pair["a"], pair["b"]
    return f"""
    <div class="pair {kind}">
      <div class="pair-score">[{pair['score']:.4f}]</div>
      <div class="pair-side">
        <div class="pair-head"><span class="badge">{a['file_name']}</span>
          <span class="chunk-idx">#{a['chunk_index']}</span></div>
        <div class="pair-path">{a['file_path']}</div>
        <div class="pair-text">{a['preview']}...</div>
      </div>
      <div class="pair-side">
        <div class="pair-head"><span class="badge">{b['file_name']}</span>
          <span class="chunk-idx">#{b['chunk_index']}</span></div>
        <div class="pair-path">{b['file_path']}</div>
        <div class="pair-text">{b['preview']}...</div>
      </div>
    </div>"""


def render_html(stats, progress):
    meta = stats["meta"]
    lengths = stats["chunk_lengths"]
    folder_labels = list(stats["folder_dist"].keys())
    folder_values = list(stats["folder_dist"].values())
    top_files = stats["top_files"]
    scatter = stats["scatter"]
    hm = stats["heatmap"]
    pca = stats["pca"]

    if lengths:
        lo, hi = min(lengths), max(lengths)
        bins = 10
        step = max(1, (hi - lo) // bins)
        hist_labels, hist_values = [], []
        for b in range(bins):
            left = lo + b * step
            right = left + step
            cnt = sum(1 for x in lengths
                      if left <= x < right or (b == bins - 1 and x == hi))
            hist_labels.append(f"{left}–{right}")
            hist_values.append(cnt)
    else:
        hist_labels, hist_values = [], []

    top_labels = [os.path.basename(t["path"]) for t in top_files]
    top_values = [t["chunks"] for t in top_files]
    scatter_data = [{"x": s["chunks"], "y": round(s["avg_len"], 1),
                     "label": s["file"]} for s in scatter]

    close_html = "".join(render_pair(p, "close")
                         for p in stats["pairs"]["close"])
    far_html = "".join(render_pair(p, "far")
                       for p in stats["pairs"]["far"])

    if progress:
        p_done = progress["done"]
        p_total = progress["total"]
        p_elapsed = fmt_duration(progress["elapsed"])
        p_rate = f"{progress['rate']:.2f} файл/с"
        p_remaining = fmt_duration(progress["remaining"])
        progress_html = f"""
        <div class="progress-grid">
          <div><b>{p_done}</b> / {p_total} файлов</div>
          <div>прошло с запуска: <b>{p_elapsed}</b></div>
          <div>скорость: <b>{p_rate}</b></div>
          <div>осталось (оценка): <b>{p_remaining}</b></div>
        </div>"""
    else:
        progress_html = '<div class="hint">Нет данных о прогрессе индексации.</div>'

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Индекс библиотеки — статистика</title>
<script src="vendor/chart.umd.min.js"></script>
<style>
  :root {{ --bg:#0f1419; --card:#1a2129; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text);
         font-family:-apple-system,Segoe UI,Roboto,sans-serif; }}
  h1 {{ font-size:24px; margin:0 0 4px; }}
  h2 {{ font-size:16px; margin:0 0 6px; color:var(--accent); }}
  .hint {{ color:var(--muted); font-size:12px; margin:0 0 12px; line-height:1.4; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:24px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr));
            gap:12px; margin-bottom:24px; }}
  .card {{ background:var(--card); border-radius:10px; padding:16px; }}
  .card .num {{ font-size:28px; font-weight:600; }}
  .card .lbl {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  .progress-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
                    gap:12px; font-size:14px; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:24px; }}
  .panel {{ background:var(--card); border-radius:10px; padding:16px; }}
  .panel.full {{ grid-column:1 / -1; }}
  canvas {{ max-height:260px; }}
  #heatmap {{ max-height:560px; width:100%; }}
  .pairs {{ display:flex; flex-direction:column; gap:10px; }}
  .pair {{ background:#111820; border-radius:10px; padding:12px;
           display:grid; grid-template-columns:70px 1fr 1fr; gap:12px; align-items:start; }}
  .pair-score {{ font-weight:600; font-size:13px; color:var(--accent); }}
  .pair.close .pair-score {{ color:#3fb950; }}
  .pair.far .pair-score {{ color:#f85149; }}
  .pair-head {{ display:flex; gap:8px; align-items:center; margin-bottom:4px; }}
  .pair-path {{ color:var(--muted); font-size:11px; margin-bottom:6px;
                word-break:break-all; }}
  .pair-text {{ font-size:12px; line-height:1.45; }}
  .badge {{ background:#1f6feb33; color:var(--accent); padding:2px 8px;
            border-radius:6px; font-size:12px; }}
  .chunk-idx {{ color:var(--muted); font-size:12px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid #2a323c; }}
  th {{ color:var(--muted); font-weight:500; }}
</style>
</head>
<body>
  <h1>Индекс библиотеки</h1>
  <div class="sub">Модель {meta['model']} · размерность {meta['dim']} ·
       собрано {meta.get('built_at', '—')}</div>

  <div class="cards">
    <div class="card"><div class="num">{stats['file_count']}</div><div class="lbl">файлов</div></div>
    <div class="card"><div class="num">{stats['chunk_count']}</div><div class="lbl">фрагментов</div></div>
    <div class="card"><div class="num">{meta['dim']}</div><div class="lbl">размерность</div></div>
    <div class="card"><div class="num">{meta['max_chars']}</div><div class="lbl">лимит символов</div></div>
  </div>

  <div class="panel full" style="margin-bottom:24px">
    <h2>Ход индексации</h2>
    <div class="hint">Сколько времени прошло с момента запуска build_index.py
      до последнего обновления прогресса, и сколько осталось по экстраполяции
      текущей скорости.</div>
    {progress_html}
  </div>

  <div class="grid">
    <div class="panel">
      <h2>Распределение длин фрагментов</h2>
      <div class="hint">Сколько фрагментов попало в каждый диапазон длины текста.
        Помогает понять, не слишком ли крупные или мелкие фрагменты.</div>
      <canvas id="hist"></canvas>
    </div>
    <div class="panel">
      <h2>Фрагменты по папкам</h2>
      <div class="hint">Доля фрагментов из каждой папки верхнего уровня внутри
        library/. Видно, какая тема представлена плотнее всего.</div>
      <canvas id="folder"></canvas>
    </div>
    <div class="panel">
      <h2>Топ файлов по числу фрагментов</h2>
      <div class="hint">Файлы, которые разбились на наибольшее число фрагментов.
        Обычно это самые длинные или самые «дробные» тексты.</div>
      <canvas id="top"></canvas>
    </div>
    <div class="panel">
      <h2>Фрагменты vs средняя длина</h2>
      <div class="hint">Каждая точка — файл. По оси X — сколько из него получилось
        фрагментов, по оси Y — средняя длина фрагмента в символах. Крупные файлы
        обычно правее, «дробные» — выше.</div>
      <canvas id="scatter"></canvas>
    </div>
  </div>

  <div class="panel full" style="margin-bottom:16px">
    <h2>Тепловая карта сходства (косинус)</h2>
    <div class="hint">Матрица попарного косинусного сходства 30 случайных
      фрагментов. Диагональ — 1.0 (фрагмент сам с собой). Яркие клетки вне
      диагонали — семантически близкие пары. Подписи — имена файлов,
      показаны не для всех строк, чтобы не перекрывались.</div>
    <canvas id="heatmap" width="1000" height="1000"></canvas>
  </div>

  <div class="panel full" style="margin-bottom:24px">
    <h2>Кластеры фрагментов (PCA 2D)</h2>
    <div class="hint">Проекция эмбеддингов на две главные оси (PCA). Близкие
      точки — семантически близкие фрагменты, цвет — папка. Подписаны не все
      точки, а каждая {PCA_LABEL_EVERY}-я, чтобы не было нагромождения.</div>
    <canvas id="pca"></canvas>
  </div>

  <div class="panel full" style="margin-bottom:24px">
    <h2>Близкие пары фрагментов</h2>
    <div class="hint">Пары с наибольшим косинусным сходством среди случайной
      выборки {PAIR_SAMPLE} фрагментов. Показывают, что модель считает
      семантически близким.</div>
    <div class="pairs">{close_html}</div>
  </div>

  <div class="panel full" style="margin-bottom:24px">
    <h2>Далёкие пары фрагментов</h2>
    <div class="hint">Пары с наименьшим косинусным сходством. Показывают, что
      модель считает семантически несвязанным.</div>
    <div class="pairs">{far_html}</div>
  </div>

  <div class="panel full">
    <h2>Все файлы</h2>
    <table>
      <tr><th>Файл</th><th>Фрагментов</th><th>Средняя длина</th></tr>
      {''.join(f"<tr><td>{s['file']}</td><td>{s['chunks']}</td><td>{round(s['avg_len'],1)}</td></tr>" for s in scatter)}
    </table>
  </div>

<script>
const hist = new Chart(document.getElementById('hist'), {{
  type:'bar',
  data:{{ labels:{json.dumps(hist_labels)},
         datasets:[{{ data:{json.dumps(hist_values)}, backgroundColor:'#58a6ff' }}] }},
  options:{{ plugins:{{legend:{{display:false}}}}, scales:{{y:{{beginAtZero:true}}}} }}
}});

const folder = new Chart(document.getElementById('folder'), {{
  type:'doughnut',
  data:{{ labels:{json.dumps(folder_labels)},
         datasets:[{{ data:{json.dumps(folder_values)},
           backgroundColor:['#58a6ff','#3fb950','#d29922','#f85149','#a371f7','#39c5cf'] }}] }},
  options:{{ plugins:{{legend:{{position:'right'}}}} }}
}});

const topChart = new Chart(document.getElementById('top'), {{
  type:'bar',
  data:{{ labels:{json.dumps(top_labels)},
         datasets:[{{ data:{json.dumps(top_values)}, backgroundColor:'#3fb950' }}] }},
  options:{{ indexAxis:'y', plugins:{{legend:{{display:false}}}},
            scales:{{x:{{beginAtZero:true}}}} }}
}});

const scatter = new Chart(document.getElementById('scatter'), {{
  type:'scatter',
  data:{{ datasets:[{{ label:'файлы', data:{json.dumps(scatter_data)},
           backgroundColor:'#a371f7' }}] }},
  options:{{ plugins:{{legend:{{display:false}}}},
            scales:{{x:{{title:{{display:true,text:'фрагментов'}}}},
                     y:{{title:{{display:true,text:'средняя длина'}}}}}} }}
}});

// ---- Тепловая карта ----
(function() {{
  const labels = {json.dumps(hm["labels"])};
  const sim = {json.dumps(hm["sim"])};
  const canvas = document.getElementById('heatmap');
  const ctx = canvas.getContext('2d');
  const n = labels.length;
  if (!n) return;

  const padLeft = 150;
  const padTop = 60;
  const padRight = 20;
  const padBottom = 80;
  const size = 760;
  const cell = size / n;
  canvas.width = padLeft + size + padRight;
  canvas.height = padTop + size + padBottom;

  function color(v) {{
    const t = Math.max(0, Math.min(1, v));
    return `rgb(${{Math.round(15 + t * 70)}},${{Math.round(20 + t * 140)}},${{Math.round(40 + t * 200)}})`;
  }}

  for (let i = 0; i < n; i++) {{
    for (let j = 0; j < n; j++) {{
      ctx.fillStyle = color(sim[i][j]);
      ctx.fillRect(padLeft + j * cell, padTop + i * cell, cell - 1, cell - 1);
    }}
  }}

  ctx.fillStyle = '#8b949e';
  ctx.font = '11px sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i < n; i++) {{
    if (i % {HEATMAP_LABEL_EVERY} === 0) {{
      const text = labels[i].length > 18 ? labels[i].slice(0, 18) + '…' : labels[i];
      ctx.fillText(text, padLeft - 8, padTop + i * cell + cell / 2);
    }}
  }}

  ctx.save();
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let j = 0; j < n; j++) {{
    if (j % {HEATMAP_LABEL_EVERY} === 0) {{
      const text = labels[j].length > 18 ? labels[j].slice(0, 18) + '…' : labels[j];
      ctx.save();
      ctx.translate(padLeft + j * cell + cell / 2, padTop + size + 10);
      ctx.rotate(-Math.PI / 3);
      ctx.fillText(text, 0, 0);
      ctx.restore();
    }}
  }}
  ctx.restore();
}})();

// ---- PCA scatter с подписями ----
(function() {{
  const points = {json.dumps(pca["points"])};
  const folders = {json.dumps(pca["folders"])};
  if (!points.length) return;

  const labelPlugin = {{
    id: 'pcaLabels',
    afterDatasetsDraw(chart) {{
      const ctx = chart.ctx;
      ctx.save();
      ctx.font = '10px sans-serif';
      ctx.fillStyle = '#e6edf3';
      ctx.textBaseline = 'bottom';
      let counter = 0;
      chart.data.datasets.forEach((ds, di) => {{
        const meta = chart.getDatasetMeta(di);
        meta.data.forEach((el, i) => {{
          if (counter % {PCA_LABEL_EVERY} === 0) {{
            const raw = ds.data[i];
            if (raw && raw.label) {{
              ctx.fillText(raw.label.slice(0, 16), el.x + 4, el.y - 4);
            }}
          }}
          counter++;
        }});
      }});
      ctx.restore();
    }}
  }};

  const datasets = folders.map(f => ({{
    label: f,
    data: points.filter(p => p.folder === f).map(p => ({{x: p.x, y: p.y, label: p.label}})),
    backgroundColor: (points.find(p => p.folder === f) || {{}}).color || '#58a6ff',
    pointRadius: 3,
  }}));

  new Chart(document.getElementById('pca'), {{
    type: 'scatter',
    data: {{ datasets }},
    plugins: [labelPlugin],
    options: {{
      plugins: {{ legend: {{ position: 'right' }} }},
      scales: {{
        x: {{ title: {{ display: true, text: 'PC1' }} }},
        y: {{ title: {{ display: true, text: 'PC2' }} }}
      }}
    }}
  }});
}})();
</script>
</body>
</html>"""
    return html


def main():
    t0 = time.time()
    os.makedirs(SITE_DIR, exist_ok=True)
    ensure_chartjs()

    embeddings, files_meta, meta, conn = load_index()
    if not files_meta:
        print("Индекс пуст — сначала запустите build_index.py")
        return

    meta["built_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    progress = get_index_progress(conn)
    stats = build_stats(embeddings, files_meta, meta)
    html = render_html(stats, progress)

    out = os.path.join(SITE_DIR, "index.html")
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(html)
    os.replace(tmp, out)

    elapsed = time.time() - t0
    print(f"Сайт сгенерирован: {out}")
    print(f"  файлов: {stats['file_count']}, фрагментов: {stats['chunk_count']}")
    print(f"  время сборки: {elapsed:.2f} с")


if __name__ == "__main__":
    main()
