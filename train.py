"""
CineMatch - data preparation + model build
Dataset: CMU Movie Summaries Corpus (Carnegie Mellon University) -
movie metadata + Wikipedia plot summaries. The corpus is filtered to the
450 best-known titles (highest box office, with a real plot summary,
1960 or later). A TF-IDF model over plot summaries + genres is built and
the full cosine-similarity matrix is precomputed for serverless inference.

Run:  python train.py   (writes model/movies.json, model/sim.npz,
                         training_log.txt)
"""
import io
import os
import json
import tarfile
import urllib.request

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "http://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz"
TOP_N = 450

tar_path = os.path.join(HERE, "MovieSummaries.tar.gz")
if not os.path.exists(tar_path):
    print("Downloading CMU Movie Summaries corpus...")
    urllib.request.urlretrieve(URL, tar_path)

with tarfile.open(tar_path, "r:gz") as tf:
    meta_raw = tf.extractfile("MovieSummaries/movie.metadata.tsv").read().decode("utf-8", "ignore")
    plot_raw = tf.extractfile("MovieSummaries/plot_summaries.txt").read().decode("utf-8", "ignore")

summaries = {}
for line in plot_raw.splitlines():
    parts = line.split("\t", 1)
    if len(parts) == 2:
        summaries[parts[0]] = parts[1].strip()

movies = []
for line in meta_raw.splitlines():
    f = line.split("\t")
    if len(f) < 9:
        continue
    wiki_id, title, date, box = f[0], f[2], f[3], f[4]
    summary = summaries.get(wiki_id, "")
    if len(summary) < 400 or not box:
        continue
    try:
        year = int(date[:4])
        revenue = float(box)
    except ValueError:
        continue
    if year < 1960:
        continue
    try:
        genres = sorted(json.loads(f[8]).values())
    except Exception:
        genres = []
    if not genres:
        continue
    movies.append({"title": title, "year": year, "genres": genres,
                   "summary": summary, "revenue": revenue})

movies.sort(key=lambda m: -m["revenue"])
seen, picked = set(), []
for m in movies:
    key = (m["title"].lower(), m["year"])
    if key in seen:
        continue
    seen.add(key)
    picked.append(m)
    if len(picked) == TOP_N:
        break

docs = [" ".join(m["genres"]) * 6 + " " + m["summary"][:800] for m in picked]
vec = TfidfVectorizer(stop_words="english", max_features=20000,
                      sublinear_tf=True)
tfidf = vec.fit_transform(docs)
sim = linear_kernel(tfidf, tfidf).astype(np.float32)
np.fill_diagonal(sim, 1.0)

os.makedirs(os.path.join(HERE, "model"), exist_ok=True)
catalog = [{"title": m["title"], "year": m["year"], "genres": m["genres"],
            "overview": (m["summary"][:240].rsplit(" ", 1)[0] + "…")}
           for m in picked]
with open(os.path.join(HERE, "model", "movies.json"), "w") as fh:
    json.dump(catalog, fh)
sim_path = os.path.join(HERE, "model", "sim.npz")
np.savez_compressed(sim_path, sim=sim)

# sanity check printed to the log
def top(title, n=5):
    i = next(k for k, m in enumerate(picked) if m["title"] == title)
    idx = np.argsort(-sim[i])[:n + 1]
    return [picked[j]["title"] for j in idx if j != i][:n]

checks = []
for probe in ["The Matrix", "Inception", "The Dark Knight", "Titanic",
              "Toy Story", "Pulp Fiction"]:
    if any(m["title"] == probe for m in picked):
        checks.append(f"  {probe} -> {', '.join(top(probe))}")

log = f"""CineMatch build log
===================
Dataset      : CMU Movie Summaries Corpus (Carnegie Mellon University) -
               movie.metadata.tsv + plot_summaries.txt (Wikipedia plots).
Filtering    : plot summary >= 400 chars, year >= 1960, has box office
               and genres; ranked by box-office revenue, de-duplicated.
Catalog size : {len(picked)} movies
TF-IDF       : TfidfVectorizer(stop_words='english', max_features=20000,
               sublinear_tf=True) over (genres x6 + first 800 chars of plot
               summary; weighting tuned so genre + premise dominate over
               full-plot word overlap)
Similarity   : cosine (linear kernel), precomputed {sim.shape} float32
Files        : model/movies.json ({os.path.getsize(os.path.join(HERE,'model','movies.json'))/1e3:.0f} KB),
               model/sim.npz ({os.path.getsize(sim_path)/1e6:.2f} MB)

Sanity checks (top recommendations)
{chr(10).join(checks)}
"""
print(log)
with open(os.path.join(HERE, "training_log.txt"), "w") as fh:
    fh.write(log)
