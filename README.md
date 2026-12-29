# ruru-photo-search

Search your photos with a sentence, on your own computer. [Français](README.fr.md)

```
$ ruru-photo-search search "a dog on a beach"
  3.91  /photos/2021/IMG_2041.jpg
  3.40  /photos/2019/summer/P1010332.jpg
```

- **Sentences in many languages**, several conditions at once, exclusions, dates.
- **Similar photos, probable copies** (resized, recompressed, retouched, mirrored), and sorting into categories you name.
- **Private**: no account, no network once the model is there. Photos are only ever read; nothing is moved or deleted.
- **Small**: about 400 lines of Python, one SQLite file. No `transformers`, no vector database.

The model is Google's [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch16-384) (Apache-2.0), run in PyTorch by code written here.

## Install

Python 3.10 or later. For an NVIDIA card, first install PyTorch as [pytorch.org](https://pytorch.org/get-started/locally/) says for your system; otherwise the line below installs the default one.

```
git clone https://github.com/Ruru-1304/ruru-photo-search
cd ruru-photo-search
pip install ".[torch]" huggingface_hub
hf download google/siglip2-so400m-patch16-384 model.safetensors tokenizer.json --revision dd658faa --local-dir siglip2
```

The model is a 4.5 GB download. Half of it is loaded for photos, half for sentences. It needs about 2 GB of video memory while indexing.

## Use

```
ruru-photo-search index /photos                       # again later: only what is new or changed
ruru-photo-search search "a birthday cake" "children" # must fit both
ruru-photo-search search "the sea" --not "a boat" --after 2020-06-01 --before 2020-09-30
ruru-photo-search similar /photos/one.jpg
ruru-photo-search duplicates
ruru-photo-search sort document "a landscape" "a person"
ruru-photo-search errors                              # files that could not be read
```

`--db` chooses the index file and `--model` the model's folder (or the variable `RURU_SIGLIP`). Options come before the command: `ruru-photo-search --db holidays.sqlite search "snow"`. HEIC and RAW files are not read.

From Python:

```python
from ruru_photo_search import Library
from ruru_photo_search.siglip import Inputs, Siglip

inputs = Inputs("siglip2")
library = Library("photos.sqlite", lambda tower: Siglip(tower, inputs))
library.index("/photos")
print(library.search(["a red car"], unwanted=["a truck"], n=5))
```

`Library` takes any engine that turns pictures and sentences into unit vectors. [ruru-atelier](https://github.com/Ruru-1304/ruru-atelier) provides one that runs on a PlayStation 4.

## Measured

| Where | Per photo |
|---|---|
| GeForce RTX 2060, 6 GB | 0.04 s |
| Desktop processor | 1.7 s |
| PlayStation 4 (ruru-atelier) | 0.87 s |

| On public photos | Result |
|---|---|
| 8,900 photos, French sentence that describes one of them | first: 71 %, in the first ten: 94 % |
| 500 photos, French sentence | first: 92 %, in the first ten: 100 % |
| 500 photos, English sentence | first: 81 %, in the first ten: 98 % |
| Two objects at once ("a dog and a bicycle") | **36 % of the results are right** |
| Copies resized, recompressed, retouched, mirrored or with text added | 250 found of 250 |
| Cropped copies | **24 found of 50** |

The photos: COCO val2017 and Crossmodal-3600, whose captions are the sentences. The 8,900-photo figures come from the PS4 engine, with the same model and nearly the same vectors: cosine 0.9998 (median) and 0.996 (worst) against this one over the same photos. The French and English sentences were written by different people, so their two lines do not compare languages.

## Limits

- Scores are relative to your library: the first result of a search for something you do not have is still a result.
- It counts badly, reads text badly, and confuses left and right. Small objects are often missed.
- `duplicates` also lists some pairs that are two shots of one scene: 60 pairs of 8,900 photos. Look before you delete.
- Dates come from the photo's own metadata (EXIF). Undated photos are left out of a search by date.
- Everything is compared at once in memory: comfortable for tens of thousands of photos, untested above 8,900.

## Privacy

The index holds the paths of your photos, their dates, and vectors that say what is in them: **protect it as you protect the photos.** This project does not recognise people, and SigLIP 2 is not made for it. If you index photos of other people for anything but private use, data protection law such as the GDPR applies to you.

## Tests

`python -m unittest discover tests` needs neither the model nor PyTorch.

Written with the help of an AI assistant (Claude).

## Licence

[MIT](LICENSE). The model and the libraries keep theirs: [NOTICE.md](NOTICE.md).
