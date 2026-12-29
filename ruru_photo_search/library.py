"""The index: one SQLite file beside your photos, which are only ever read."""
import hashlib
import sqlite3
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
SCHEMA = """
create table if not exists photos(id integer primary key, path text unique, bytes int, modified int, sha256 blob,
    width int, height int, taken text, vector blob, contrast blob, error text);
create index if not exists photos_sha256 on photos(sha256);
"""


def open_photo(file):
    """-> the picture turned as its EXIF says, (width, height) as stored, and the day it was taken or None."""
    image = Image.open(file)
    image.draft("RGB", (768, 768))
    exif, size = image.getexif(), image.size
    taken = exif.get_ifd(0x8769).get(36867) or exif.get(306)
    return ImageOps.exif_transpose(image).convert("RGB"), size, str(taken)[:10].replace(":", "-") if taken else None


def contrast_print(image):
    """256 bits, 16 x 16: is a pixel lighter than its left neighbour? A resized or recompressed copy keeps nearly all."""
    x = np.asarray(image.convert("L").resize((17, 16), Image.LANCZOS), np.int16)
    return np.packbits(x[:, 1:] > x[:, :-1]).tobytes()


class Library:
    """engine(tower) -> a function that turns a list (images for "vision", sentences for "text") into unit vectors.
    With the same weights, an index started by one engine can be continued or searched with another."""

    def __init__(self, file, engine=None):
        self.db = sqlite3.connect(file)
        self.db.executescript("pragma journal_mode=wal;" + SCHEMA)
        self._engine, self._towers, self._all = engine, {}, None

    def close(self):
        self.db.close()

    def encode(self, tower, things):
        if tower not in self._towers:
            if not self._engine:
                raise RuntimeError("this library was opened without an engine")
            self._towers[tower] = self._engine(tower)
        return self._towers[tower](things)

    # ---- indexing --------------------------------------------------------------------------------------------------

    def index(self, folder, batch=16, say=print):
        """Reads what is new or changed in a folder. Can be stopped at any time: the next call goes on from there."""
        folder = Path(folder).resolve()
        if not folder.is_dir():      # (an unplugged disk must not look like a folder whose photos were all deleted)
            raise NotADirectoryError(folder)
        known = {p: (b, m) for p, b, m in self.db.execute("select path,bytes,modified from photos")}
        seen, waiting, done, t = set(), [], 0, time.time()
        columns = "insert or replace into photos(path,bytes,modified,sha256,width,height,taken,vector,contrast) values(?,?,?,?,?,?,?,?,?)"

        def flush():
            nonlocal done
            if waiting:
                vectors = self.encode("vision", [image for _, image, _ in waiting])
                with self.db:
                    self.db.executemany(columns, [(*row, v.astype(np.float16).tobytes(), c)
                                                  for (row, _, c), v in zip(waiting, vectors)])
                done += len(waiting)
                waiting.clear()
                if done % (batch * 20) == 0:
                    say(f"{done} photos, {(time.time() - t) / done:.2f} s each", flush=True)

        for f in sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS):
            path = str(f)
            seen.add(path)
            try:
                stat = f.stat()
                if known.get(path) == (stat.st_size, stat.st_mtime_ns):
                    continue
                sha = hashlib.sha256(f.read_bytes()).digest()
                same = self.db.execute("select width,height,taken,vector,contrast from photos where sha256=? and "
                                       "vector not null", (sha,)).fetchone()
                row = (path, stat.st_size, stat.st_mtime_ns, sha)
                if same:             # the same file elsewhere: nothing to compute
                    with self.db:
                        self.db.execute(columns, row + same)
                    continue
                image, size, taken = open_photo(f)
                image.thumbnail((768, 768))
                waiting.append((row + size + (taken,), image, contrast_print(image)))
            except Exception as e:   # one unreadable photo does not stop the others: it is written down
                size, modified = (stat.st_size, stat.st_mtime_ns) if f.exists() else (0, 0)
                with self.db:
                    self.db.execute("insert or replace into photos(path,bytes,modified,error) values(?,?,?,?)",
                                    (path, size, modified, f"{type(e).__name__}: {e}"[:200]))
            if len(waiting) == batch:
                flush()
        flush()
        gone = [p for p in known if Path(p).is_relative_to(folder) and p not in seen]
        with self.db:
            self.db.executemany("delete from photos where path=?", [(p,) for p in gone])
        self._all = None
        return dict(analysed=done, removed=len(gone), seconds=round(time.time() - t))

    def errors(self):
        return self.db.execute("select path,error from photos where error not null order by path").fetchall()

    # ---- searching -------------------------------------------------------------------------------------------------

    def _load(self):
        if self._all is None:
            rows = self.db.execute("select path,vector,contrast,taken from photos where vector not null order by id").fetchall()
            if not rows:
                raise LookupError("the index is empty: index a folder first")
            self._all = ([r[0] for r in rows], np.stack([np.frombuffer(r[1], np.float16) for r in rows]).astype(np.float32),
                         np.stack([np.frombuffer(r[2], np.uint8) for r in rows]), [r[3] or "" for r in rows])
        return self._all

    def search(self, wanted, unwanted=(), n=10, after=None, before=None):
        """-> [(path, score)]. Each sentence is judged on the scale of this library (standard deviations), and a photo is
        worth its worst wanted sentence. `after` and `before` are days, "2020-01-31"; undated photos are then left out."""
        if not wanted:
            raise ValueError("at least one sentence to look for")
        paths, vectors, _, days = self._load()
        z = self.encode("text", [*wanted, *unwanted]) @ vectors.T
        z = (z - z.mean(1, keepdims=True)) / np.maximum(z.std(1, keepdims=True), 1e-6)
        yes, no = z[:len(wanted)], z[len(wanted):]
        score = yes.min(0) + .1 * yes.mean(0) - (np.maximum(no.max(0) - 1, 0) if len(no) else 0)
        if after or before:
            keep = [bool(d) and (not after or d >= after) and (not before or d <= before) for d in days]
            score = np.where(keep, score, -np.inf)
        return [(paths[i], round(float(score[i]), 2)) for i in np.argsort(-score)[:n] if score[i] > -np.inf]

    def similar(self, file, n=10):
        """-> [(path, cosine)], the closest first."""
        paths, vectors, _, _ = self._load()
        c = vectors @ self.encode("vision", [open_photo(file)[0]])[0]
        return [(paths[i], round(float(c[i]), 3)) for i in np.argsort(-c)[:n]]

    def duplicates(self):
        """-> [(path, path, cosine, bits that differ)]: copies, also resized, recompressed, retouched or mirrored, and
        some crops. Two shots of one scene can be listed too: look before you delete. Nothing is deleted here."""
        paths, vectors, prints, _ = self._load()
        bits = np.unpackbits(prints, axis=1).astype(np.float32) * 2 - 1
        mirror = -bits.reshape(-1, 16, 16)[:, :, ::-1].reshape(-1, 256)
        found = []
        for a in range(0, len(paths), 1024):
            c = vectors[a:a + 1024] @ vectors.T
            h = 128 - np.maximum(bits[a:a + 1024] @ bits.T, bits[a:a + 1024] @ mirror.T) / 2
            pairs = ((h <= 24) & (c > .7)) | ((h <= 40) & (c > .85)) | ((h <= 110) & (c > .92)) | (c > .97)
            found += [(paths[i + a], paths[j], float(c[i, j]), int(h[i, j])) for i, j in zip(*np.nonzero(pairs)) if i + a < j]
        return found

    def sort(self, names, template="a photo of {}"):
        """-> [(path, the name that fits best, by how much)]"""
        if len(names) < 2:
            raise ValueError("at least two names to choose from")
        paths, vectors, _, _ = self._load()
        z = vectors @ self.encode("text", [template.format(x) for x in names]).T
        z = z - z.mean(0)
        top = np.sort(z, 1)
        return [(p, names[k], round(float(m), 3)) for p, k, m in zip(paths, z.argmax(1), top[:, -1] - top[:, -2])]
