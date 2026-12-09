<p align="center">
  <img src="src/embedding_viewer/static/fishstick.png" alt="Fishstick logo: a fish stick with x, y, z carved into it" width="360">
</p>

# Fishstick · Persona Sea

[![Live demo on Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Space-persona--sea-yellow)](https://huggingface.co/spaces/Schwaartz/persona-sea)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-persona--embeddings-yellow)](https://huggingface.co/EdwardHuy/persona-embeddings)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-persona--queries-yellow)](https://huggingface.co/datasets/EdwardHuy/persona-queries)
[![GitHub: persona-embeddings](https://img.shields.io/badge/GitHub-persona--embeddings-181717?logo=github)](https://github.com/schwaartz/persona-embeddings)
[![GitHub: persona-queries](https://img.shields.io/badge/GitHub-persona--queries-181717?logo=github)](https://github.com/schwaartz/persona-queries)

An interactive 3D viewer for persona embeddings, made to go with the
[ANLP persona-embedding project](../anlp-project). Every fish is a synthetic Belgian persona from
[NVIDIA Nemotron-Personas-Belgium](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Belgium)
(CC BY 4.0). Fish that swim close together have close embeddings. You can swim around, cast a
text query into the water and watch which personas come to it.

The personas are embedded with **Fishstick**
([EdwardHuy/persona-embeddings](https://huggingface.co/EdwardHuy/persona-embeddings)), our
Qwen3-Embedding-0.6B fine-tuned with LoRA to find a person from a short description. There is
one model per language: `en/` and `nl/`. A sea built with the small multilingual base model
`intfloat/multilingual-e5-small` on the same personas shows what fine-tuning changed.

![The viewer: a search for "a retired teacher who goes birdwatching in the Ardennes" lights up the best matches in the sea (E5-small sea)](docs/screenshot.png)

## Quick start

```bash
uv sync
uv run sea serve                            # http://127.0.0.1:8765
```

Two built seas come with the repo, so the viewer works straight away: `seas/fishstick-en-1000/`
and `seas/e5-small-en-1000/`, the same 1,000 English personas embedded with Fishstick and with
E5-small. Live queries still need the model, which is downloaded on first use. To build the
seas yourself, or other ones:

```bash
uv run sea build -n 1000                    # Fishstick → seas/fishstick-en-1000/
uv run sea build -n 1000 --model e5-small   # same personas, base model → seas/e5-small-en-1000/
```

The build reuses the dataset parquet that `../anlp-project` already cached. It falls back to
`$SEA_PERSONAS_PARQUET` and then to a Hugging Face download. Fishstick only downloads the folder
of the split's language (about 1.2 GB). The browser needs WebGL.

Fishstick is a 0.6B model and an English profile is about 1,300 tokens, so the build is slow on
a CPU: about 6 s per persona on 6 threads (1,000 personas ≈ 1.5 h, 3,000 ≈ 5 h). Use
`--device cuda` with a CUDA build of torch if a GPU is free. E5-small builds 1,000 personas in
about 2 minutes. Live queries take well under a second with either model.

## What you can do

| | |
|---|---|
| **Swim** | `WASD` to move, `Space`/`C` up and down, drag to look, right-drag to orbit, scroll to dive, `Shift` to go faster, `H` to return home |
| **Meet a fish** | Click a fish to see its full persona, hobbies and nearest neighbours. Lines connect it to its neighbours. |
| **Cast a lure** | Describe someone ("a retired teacher who goes birdwatching in the Ardennes"). The query is embedded, the best matches light up and a lure appears where the query would live in the sea. |
| **Like X, but…** | In a fish's panel, nudge its embedding with text ("…more into heavy metal") and see who you end up with: `normalize(v_fish + 0.8·v_text)`. |
| **In between** | `Shift`+click a second fish to find who lives *between* the two (the midpoint of both embeddings). |
| **Find a partner** | In a fish's panel: the best partners by embedding similarity, close in age and living nearby. Each match shows a compatibility %, the age gap and the distance. |
| **Matchmaking night** | Pairs every (single) man with a woman so that the summed compatibility is maximal (Hungarian algorithm), and draws a pink thread between each couple. Shows average age gap and distance compared with random pairs. |
| **Currents** | Colour the whole sea along a semantic axis, `sim(·, "sporty") − sim(·, "bookish")`, to see whether that direction follows the layout. Presets are included. |
| **Schools** | K-means clusters, named by over-represented words, with demographic traits shown. Colour by region, age, sex, education, occupation, etc. Click a legend entry to highlight that group. |
| **Curiosities** | The loneliest fish (lowest mean similarity to its 10 nearest neighbours) and the closest twins. |
| **Guided tour** | `T` swims from school to school with captions. Useful as a hands-free demo. |

## Matchmaking

Settings are in the *Matchmaking* tab: who you are looking for (opposite sex, same sex, anyone),
how much the **age gap** and the **distance** matter, and *singles only* (excludes `Partnered`
and cohabiting personas). The score is

```
score  = z(cos) − w_age · (Δage / 5 y)² − w_dist · (km / 30 km)
compat = sigmoid(score)
```

`z(cos)` is the cosine similarity standardised over random pairs, because the raw cosines of
the E5 model are all bunched between 0.85 and 0.95. With weight 1 (*matters*), a 5-year gap
costs as much as one standard deviation of similarity, and so does 30 km. The age penalty is
quadratic, so large gaps are punished hard. Distances are great-circle distances between
municipality centres. The coordinates come from Wikidata (CC0) and are stored in
`resources/be_municipalities.json`; all 581 municipalities in the dataset are covered. Six of them
were added by hand.

With the E5 base model, 3,000 personas and default settings, matchmaking night pairs 626 couples with an average
age gap of about 3 years and about 20 km apart, against 23 years and 78 km for random pairs.

## Models

```bash
uv run sea build --model fishstick --split nl_BE -n 1000   # Dutch personas with Fishstick nl/
uv run sea build --model /path/to/model --name my-model-en-1000 \
    --query-prefix "" --passage-prefix "" -n 1000          # any sentence-transformers model
```

`--model fishstick` (the default) picks `fishstick-en` or `fishstick-nl` from `--split`. Other
presets: `e5-small`, `e5-base` and `qwen3-0.6b` (the untuned Qwen3-Embedding baseline).

Keep the same `--split`, `-n` and `--seed` for every sea, so all seas contain **the same personas
in the same order**. Switching between them in the *Sea* dropdown then animates every fish from
its old position to its new one. It shows directly how fine-tuning reorganised the space.

The query and passage prefixes are saved in the sea's `manifest.json`, so the server embeds live
queries the same way the build did. Fishstick gets the `query` prompt it was trained with
(*"Given a short description of a person, retrieve the full profile of that person"*) on
queries and no prompt on profiles. Personas are embedded in the `[field] value` format of
`merge_fields` in the ANLP project, the format Fishstick was trained on, and truncated to the
model's `max_seq_length` (1536 tokens for Fishstick: a whole English profile; Dutch profiles
are longer and lose their last fields).

The Fishstick logo is the same as in
[persona-embeddings](https://github.com/schwaartz/persona-embeddings). Fishstick weights are
derived from [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
(Apache 2.0).

Other knobs: `--split nl_BE` for Dutch, `--layout pca` instead of UMAP, `--schools 14`, `--threads`.
`uv run sea arrange seas/<name> [--layout umap|pca|keep] [--schools 10]` recomputes the 3D
layout and/or clusters without re-embedding (seconds instead of minutes or hours). Copying a sea and
re-arranging it with `--layout pca` gives a second sea with the same personas, so you can morph
between the UMAP and PCA views.

## Layout

```
src/embedding_viewer/
  data.py      parquet sampling, name extraction, document formatting
  embed.py     sentence-transformers wrapper + model presets
  build.py     embed → UMAP 3D → k-means schools → seas/<name>/
  matchmaking.py  partner score, best partners, optimal pairing
  geo.py       municipality coordinates + haversine distance
  server.py    FastAPI: /api/sea/{name}/{search,nudge,blend,current,persona,curiosities,partners,matchmaking}
  cli.py       `sea build | arrange | serve`
  static/      three.js front end (no build step; three.js is vendored)
tests/         fast tests with a synthetic sea and a stub embedder
```

A sea on disk contains `manifest.json`, `fish.json` (3D position and metadata, for the browser),
`embeddings.npy` (float16, L2-normalised) and `personas.jsonl` (full records). `seas/` is ignored by git,
except the two demo seas.

```bash
uv run pytest
```

## Notes and caveats

- The 3D positions are a UMAP projection, so distances in 3D are only approximate. Search,
  neighbours, nudges and currents use the real cosine similarities in the full embedding space.
  A query's lure is placed at the softmax-weighted mean position of its best matches.
- With the base e5-small model, the clusters split largely by **sex and region**, more than by
  interests. Pronouns and place names dominate the embedding. This makes a useful "before"
  picture for the fine-tuned model.
- Torch is installed from the CPU wheel index (see `[tool.uv.sources]` in `pyproject.toml`) to
  keep the environment small and leave the shared GPU alone.

## Ideas for later

- A dating-app mode, where the user describes themselves, is placed in the sea, and gets matched with the partner settings.
- A job-matching mode, with vacancies as a second kind of creature in the same space.
- Morphing between the `en` and `nl` translations of the same personas, to see how multilingual
  the space is.
