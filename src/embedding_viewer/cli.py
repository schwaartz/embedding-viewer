"""Command line entry point: ``uv run sea build`` and ``uv run sea serve``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .embed import PRESETS, resolve_spec

DEFAULT_SEAS = Path("seas")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sea", description="Swim through a sea of personas.")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="sample, embed and lay out personas")
    b.add_argument("--name", help="sea name (default: <model>-<split>-<n>)")
    b.add_argument("--model", default="fishstick",
                   help=f"preset ({', '.join(PRESETS)}), 'fishstick' (the Fishstick model for the "
                        "split's language) or any sentence-transformers id/path")
    b.add_argument("--query-prefix", help="override the query prefix of the model")
    b.add_argument("--passage-prefix", help="override the passage prefix of the model")
    b.add_argument("--max-seq-length", type=int)
    b.add_argument("--split", default="en_BE", choices=["en_BE", "nl_BE", "fr_BE", "de_BE"])
    b.add_argument("-n", "--count", type=int, default=3000, help="number of personas")
    b.add_argument("--seed", type=int, default=0, help="sampling seed; same seed = same personas")
    b.add_argument("--parquet", help="explicit path to a Nemotron-Personas-Belgium parquet")
    b.add_argument("--layout", default="umap", choices=["umap", "pca"])
    b.add_argument("--schools", type=int, default=14, help="number of clusters")
    b.add_argument("--device", default="cpu", help="cpu, cuda, cuda:0 ...")
    b.add_argument("--threads", type=int, help="CPU threads for torch (default: half the cores)")
    b.add_argument("--batch-size", type=int, default=16)
    b.add_argument("--seas-dir", type=Path, default=DEFAULT_SEAS)

    r = sub.add_parser("arrange", help="recompute the 3D layout and schools of an existing sea")
    r.add_argument("sea", type=Path, help="path to the sea directory")
    r.add_argument("--layout", default="umap", choices=["umap", "pca", "keep"])
    r.add_argument("--schools", type=int, default=14)
    r.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("serve", help="start the web viewer")
    s.add_argument("--seas-dir", type=Path, default=DEFAULT_SEAS)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--device", default="cpu", help="device for embedding live queries")

    args = parser.parse_args(argv)

    if args.command == "build":
        from .build import build_sea

        model = args.model
        if model == "fishstick":
            language = args.split.split("_")[0]
            if f"fishstick-{language}" not in PRESETS:
                parser.error(f"Fishstick has no {language} model; use --split en_BE or nl_BE, or another --model")
            model = f"fishstick-{language}"
        spec = resolve_spec(model, args.query_prefix, args.passage_prefix, args.max_seq_length)
        short = model if model in PRESETS else Path(model).name.lower().replace("_", "-")
        short = short.removesuffix(f"-{args.split.split('_')[0]}")
        name = args.name or f"{short}-{args.split.split('_')[0]}-{args.count}"
        build_sea(args.seas_dir / name, spec, split=args.split, n=args.count, seed=args.seed,
                  parquet=args.parquet, layout=args.layout, schools=args.schools,
                  device=args.device, threads=args.threads, batch_size=args.batch_size)
    elif args.command == "arrange":
        from .build import arrange_sea

        arrange_sea(args.sea, args.layout, args.schools, args.seed)
    else:
        import uvicorn

        from .server import create_app

        print(f"Persona sea at http://{args.host}:{args.port}")
        uvicorn.run(create_app(args.seas_dir, args.device), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
