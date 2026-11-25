# Persona Sea 🐟

An interactive 3D viewer for persona embeddings, made to go with the
[ANLP persona-embedding project](../anlp-project). Every fish is a synthetic Belgian persona from
[NVIDIA Nemotron-Personas-Belgium](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Belgium)
(CC BY 4.0). Fish that swim close together have close embeddings. You can swim around, cast a
text query into the water and watch which personas come to it.

Until the fine-tuned persona model is available, a small multilingual base model
(`intfloat/multilingual-e5-small`) is used. It runs on the CPU.

## Quick start

```bash
uv sync
uv run sea build -n 3000          # sample, embed, lay out → seas/e5-small-en-3000/
uv run sea serve                   # http://127.0.0.1:8765
```

The build reuses the dataset parquet that `../anlp-project` already cached. It falls back to
`$SEA_PERSONAS_PARQUET` and then to a Hugging Face download. Building 3,000 personas takes about
7 minutes on 6 CPU threads. The browser needs WebGL.

## What you can do

| | |
|---|---|
| **Swim** | `WASD` to move, `Space`/`C` up and down, drag to look, right-drag to orbit, scroll to dive, `Shift` to go faster, `H` to return home |
| **Meet a fish** | Click a fish to see its full persona, hobbies and nearest neighbours. Lines connect it to its neighbours. |
| **Cast a lure** | Describe someone ("a retired teacher who goes birdwatching in the Ardennes"). The query is embedded, the best matches light up and a lure appears where the query would live in the sea. |
| **Like X, but…** | In a fish's panel, nudge its embedding with text ("…more into heavy metal") and see who you end up with: `normalize(v_fish + 0.8·v_text)`. |
| **Matchmaker** | `Shift`+click a second fish to find who lives *between* the two (the midpoint of both embeddings). |
| **Currents** | Colour the whole sea along a semantic axis, `sim(·, "sporty") − sim(·, "bookish")`, to see whether that direction follows the layout. Presets are included. |
| **Schools** | K-means clusters, named by over-represented words, with demographic traits shown. Colour by region, age, sex, education, occupation, etc. Click a legend entry to highlight that group. |
| **Curiosities** | The loneliest fish (lowest mean similarity to its 10 nearest neighbours) and the closest twins. |
| **Guided tour** | `T` swims from school to school with captions. Useful as a hands-free demo. |

## Plugging in the fine-tuned model

Any sentence-transformers model directory or Hugging Face id works:

```bash
uv run sea build --model /path/to/persona-model --name finetuned-en-3000 \
    --query-prefix "" --passage-prefix "" -n 3000
```

Keep the same `--split`, `-n` and `--seed` as the base-model sea, so both seas contain **the same
personas in the same order**. Switching between them in the *Sea* dropdown then animates every
fish from its old position to its new one. It shows directly how fine-tuning reorganised the space.

Model presets: `e5-small` (default), `e5-base`, `qwen3-0.6b` (the Qwen3-Embedding baseline, which
is slow on a CPU; add `--device cuda` if a GPU is free). The query and passage prefixes are saved in
the sea's `manifest.json`, so the server embeds live queries the same way the build did.
Personas are embedded in the `[field] value` format of `merge_fields` in the ANLP project and
truncated to the model's `max_seq_length`.

Other knobs: `--split nl_BE` for Dutch, `--layout pca` instead of UMAP, `--schools 14`, `--threads`.
`uv run sea arrange seas/<name> [--layout umap|pca|keep] [--schools 10]` recomputes the 3D
layout and/or clusters without re-embedding (seconds instead of minutes). Copying a sea and
re-arranging it with `--layout pca` gives a second sea with the same personas, so you can morph
between the UMAP and PCA views.

## Layout

```
src/embedding_viewer/
  data.py      parquet sampling, name extraction, document formatting
  embed.py     sentence-transformers wrapper + model presets
  build.py     embed → UMAP 3D → k-means schools → seas/<name>/
  server.py    FastAPI: /api/sea/{name}/{search,nudge,blend,current,persona,curiosities}
  cli.py       `sea build | arrange | serve`
  static/      three.js front end (no build step; three.js is vendored)
tests/         fast tests with a synthetic sea and a stub embedder
```

A sea on disk contains `manifest.json`, `fish.json` (3D position and metadata, for the browser),
`embeddings.npy` (float16, L2-normalised) and `personas.jsonl` (full records). `seas/` is ignored by git.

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

- A dating-app mode, where the user describes themselves and is placed in the sea.
- A job-matching mode, with vacancies as a second kind of creature in the same space.
- Morphing between the `en` and `nl` translations of the same personas, to see how multilingual
  the space is.
