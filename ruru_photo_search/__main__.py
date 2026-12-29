"""Command line: python -m ruru_photo_search --help"""
import argparse
import os
import sys
from pathlib import Path

from .library import Library
from .siglip import Inputs, Siglip

MODEL, REVISION = "google/siglip2-so400m-patch16-384", "dd658faa"


def main():
    p = argparse.ArgumentParser(prog="ruru-photo-search", description="Search your photos with a sentence.")
    p.add_argument("--db", default="photos.sqlite", help="the index file (default: %(default)s)")
    p.add_argument("--model", default=os.environ.get("RURU_SIGLIP", "siglip2"), help="folder of the model (default: %(default)s)")
    p.add_argument("--device", help="cuda, cuda:1, cpu... (default: the graphics card if there is one)")
    s = p.add_subparsers(dest="do", required=True)
    s.add_parser("index", help="read the new and changed photos of a folder").add_argument("folder")
    a = s.add_parser("search", help="photos that fit every sentence")
    a.add_argument("sentence", nargs="+")
    a.add_argument("--not", dest="unwanted", action="append", default=[], metavar="SENTENCE", help="what must not be there")
    a.add_argument("--after", metavar="YYYY-MM-DD")
    a.add_argument("--before", metavar="YYYY-MM-DD")
    a.add_argument("-n", type=int, default=10)
    a = s.add_parser("similar", help="photos that look like this one")
    a.add_argument("photo")
    a.add_argument("-n", type=int, default=10)
    s.add_parser("duplicates", help="probable copies; nothing is deleted")
    a = s.add_parser("sort", help="give each photo the name that fits best")
    a.add_argument("name", nargs="+")
    a.add_argument("--template", default="a photo of {}")
    s.add_parser("errors", help="photos that could not be read")
    o = p.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    inputs = None

    def engine(tower):
        nonlocal inputs
        if not (Path(o.model) / "model.safetensors").exists():
            sys.exit(f"no model in {o.model}. To download it (4.5 GB):\n"
                     f"  hf download {MODEL} model.safetensors tokenizer.json --revision {REVISION} --local-dir {o.model}")
        inputs = inputs or Inputs(o.model)
        return Siglip(tower, inputs, o.device)

    if o.do != "index" and not Path(o.db).exists():
        sys.exit(f"no index at {o.db}: run `index` first")
    library = Library(o.db, engine)
    try:
        if o.do == "index":
            print(library.index(o.folder))
        elif o.do == "search":
            for path, score in library.search(o.sentence, o.unwanted, o.n, o.after, o.before):
                print(f"{score:6.2f}  {path}")
        elif o.do == "similar":
            for path, cosine in library.similar(o.photo, o.n):
                print(f"{cosine:.3f}  {path}")
        elif o.do == "duplicates":
            for a, b, cosine, bits in library.duplicates():
                print(f"{cosine:.3f} {bits:3}  {a}  {b}")
        elif o.do == "sort":
            for path, name, margin in library.sort(o.name, o.template):
                print(f"{name}\t{margin}\t{path}")
        else:
            for path, error in library.errors():
                print(f"{path}: {error}")
    except (LookupError, ValueError, NotADirectoryError) as e:
        sys.exit(f"{type(e).__name__}: {e}")
    finally:
        library.close()


if __name__ == "__main__":
    main()
