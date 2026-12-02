"""CineMatch - Flask app (Vercel serverless entry point).
Inference is pure NumPy: the cosine-similarity matrix is precomputed
offline by train.py, so no ML library is needed at request time."""
import os
import json
import numpy as np
from flask import Flask, request, jsonify, send_from_directory

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(BASE, "model", "movies.json")) as fh:
    MOVIES = json.load(fh)
SIM = np.load(os.path.join(BASE, "model", "sim.npz"))["sim"]
INDEX = {m["title"].lower(): i for i, m in enumerate(MOVIES)}

app = Flask(__name__)


@app.route("/")
def home():
    return send_from_directory(os.path.join(BASE, "public"), "index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "catalog_size": len(MOVIES)})


@app.route("/api/movies")
def movies():
    return jsonify([m["title"] for m in MOVIES])


@app.route("/api/recommend", methods=["GET", "POST"])
def recommend():
    if request.method == "POST":
        title = (request.get_json(force=True) or {}).get("title", "")
    else:
        title = request.args.get("title", "")
    key = title.strip().lower()
    if key in INDEX:
        i = INDEX[key]
    else:                                    # fall back to substring match
        hits = [k for k in INDEX if key and key in k]
        if not hits:
            return jsonify({"error": f"'{title}' is not in the catalog. "
                                     "Try one of the suggested titles."}), 404
        i = INDEX[sorted(hits, key=len)[0]]
    order = np.argsort(-SIM[i])
    recs = []
    for j in order:
        if j == i:
            continue
        m = MOVIES[j]
        recs.append({"title": m["title"], "year": m["year"],
                     "genres": m["genres"], "overview": m["overview"],
                     "match": round(float(SIM[i][j]) * 100, 1)})
        if len(recs) == 10:
            break
    return jsonify({"movie": MOVIES[i], "recommendations": recs})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5003, debug=False)
