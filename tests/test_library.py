"""The index and the searches with a stand-in engine: no model, no graphics card. python -m unittest discover tests"""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ruru_photo_search import Library

COLOURS = {"red": (200, 30, 30), "green": (30, 200, 30), "blue": (30, 30, 200)}


def picture(colour, seed, size=(320, 240)):
    small = np.random.default_rng(seed).integers(0, 56, (12, 16, 1), np.uint8).repeat(3, 2)
    return Image.fromarray(np.clip(np.asarray(Image.fromarray(small).resize(size, Image.BICUBIC)).astype(int) + COLOURS[colour], 0, 255).astype(np.uint8))


class Engine:
    """A photo's vector is its mean colour; a sentence's, the colours it names."""
    calls = 0

    def __init__(self, tower):
        self.tower = tower

    def __call__(self, things):
        if self.tower == "vision":
            Engine.calls += len(things)
            v = np.array([np.asarray(t, np.float32).mean((0, 1)) for t in things])
        else:
            v = np.array([sum(np.array(c, np.float32) for name, c in COLOURS.items() if name in t) for t in things])
        v = v - 60
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class LibraryTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp()).resolve()
        self.photos = self.dir / "photos"
        self.photos.mkdir()
        for i, c in enumerate(["red", "red", "green", "blue"]):
            exif = Image.Exif()
            exif[306] = f"202{i}:05:01 10:00:00"
            picture(c, i).save(self.photos / f"{i}-{c}.png", exif=exif)
        self.library = Library(self.dir / "index.sqlite", Engine)
        self.quiet = lambda *a, **k: None
        Engine.calls = 0

    def tearDown(self):
        self.library.close()
        shutil.rmtree(self.dir)

    def index(self):
        return self.library.index(self.photos, say=self.quiet)

    def names(self, found):
        return [Path(p).name for p, _ in found]

    def test_only_new_and_changed_photos_are_read(self):
        self.assertEqual(self.index()["analysed"], 4)
        self.assertEqual(self.index()["analysed"], 0)
        shutil.copy(self.photos / "0-red.png", self.photos / "copy.png")
        self.assertEqual((self.index()["analysed"], Engine.calls), (0, 4))      # same bytes: known already
        os.remove(self.photos / "2-green.png")
        self.assertEqual(self.index()["removed"], 1)

    def test_missing_folder_keeps_the_index(self):
        self.index()
        self.photos.rename(self.dir / "elsewhere")
        with self.assertRaises(NotADirectoryError):
            self.index()
        self.assertEqual(len(self.library.search(["red"])), 4)
        (self.dir / "elsewhere").rename(self.photos)

    def test_sibling_folder_is_left_alone(self):
        self.index()
        other = self.dir / "photos-2"
        other.mkdir()
        picture("blue", 9).save(other / "b.png")
        self.library.index(other, say=self.quiet)
        self.assertEqual(self.index()["removed"], 0)
        self.assertEqual(len(self.library.search(["blue"])), 5)

    def test_unreadable_photo_is_noted(self):
        (self.photos / "broken.jpg").write_bytes(b"not a photo")
        self.assertEqual(self.index()["analysed"], 4)
        self.assertEqual([Path(p).name for p, _ in self.library.errors()], ["broken.jpg"])

    def test_search(self):
        self.index()
        self.assertEqual(set(self.names(self.library.search(["red"], n=2))), {"0-red.png", "1-red.png"})
        self.assertEqual(self.names(self.library.search(["red"], n=9, after="2021-01-01", before="2021-12-31")), ["1-red.png"])
        with self.assertRaises(ValueError):
            self.library.search([])

    def test_empty_index(self):
        with self.assertRaises(LookupError):
            self.library.search(["red"])

    def test_similar_and_sort(self):
        self.index()
        self.assertEqual(self.names(self.library.similar(self.photos / "3-blue.png", 1)), ["3-blue.png"])
        self.assertEqual([name for _, name, _ in self.library.sort(["red", "green", "blue"])], ["red", "red", "green", "blue"])

    def test_duplicates(self):
        picture("red", 0).resize((160, 120)).save(self.photos / "small.jpg", quality=60)
        picture("red", 0).transpose(Image.FLIP_LEFT_RIGHT).save(self.photos / "mirror.png")
        self.index()
        pairs = {frozenset((Path(a).name, Path(b).name)) for a, b, _, bits in self.library.duplicates() if bits <= 24}
        self.assertEqual(pairs, {frozenset(p) for p in (("0-red.png", "small.jpg"), ("0-red.png", "mirror.png"), ("small.jpg", "mirror.png"))})


if __name__ == "__main__":
    unittest.main()
