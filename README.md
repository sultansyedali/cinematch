# 🎬 CineMatch — Movie Recommender

A content-based movie recommendation engine. Pick a film you love from a
catalog of 450 well-known titles and CineMatch returns the 10 closest
matches as styled cards (title, year, genres, plot snippet, match score).
No copyrighted poster artwork is used — every card is a CSS gradient styled
by genre.

**Live demo:** https://cinematch-ashy-three.vercel.app

## How it works

* **Dataset (real):** CMU Movie Summaries Corpus (Carnegie Mellon
  University) — movie metadata + Wikipedia plot summaries. Filtered to the
  450 best-known titles (highest box office, real plot summary ≥ 400 chars,
  1960 or later, de-duplicated).
* **Method:** TF-IDF (`TfidfVectorizer`, 20,000 features, word unigrams,
  sublinear TF) over each film's genres (weighted ×6) + the opening of its
  plot summary, then **cosine similarity** between all films. The full
  450×450 similarity matrix is precomputed offline by `train.py`, so the
  live app needs only NumPy — no ML library at request time.
* **Sanity checks** (from `training_log.txt`):
  *Toy Story → Toy Story 2, Toy Story 3, Shrek 2, Monsters, Inc., A Bug's Life* ·
  *The Dark Knight → Batman, Batman Forever, Batman Begins, The Dark Knight Rises* ·
  *Inception → Unbreakable, Hannibal, Shutter Island, Fatal Attraction, Super 8*

## Tech stack

Python · Flask · NumPy · (offline: scikit-learn for TF-IDF) · vanilla
HTML/CSS/JS. Whole project ≈ 0.9 MB (similarity matrix 0.71 MB).

## Run locally

```bash
pip install -r requirements.txt
python api/index.py          # http://localhost:5003
python train.py              # (optional) rebuild catalog + similarity
                             # matrix; downloads the CMU corpus (~48 MB)
```

## Deploy to Vercel

```bash
npm i -g vercel   # once
vercel deploy     # from this folder; vercel.json routes all traffic
                  # to the Flask function in api/index.py
```

## API

* `GET /api/movies` — all catalog titles (powers the search suggestions).
* `POST /api/recommend` — JSON body: `title`. Returns the matched movie and
  its top-10 recommendations with match percentages. Unknown titles get a
  helpful 404.

---

**Author:** Ali Hassan Hashmi — BSAI student at Superior University,
Python/AI developer, Founder of Hashmi Digital.
