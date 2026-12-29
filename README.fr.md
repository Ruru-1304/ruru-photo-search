# ruru-photo-search

Retrouver ses photos avec une phrase, sur son propre ordinateur. [English](README.md)

```
$ ruru-photo-search search "un chien sur une plage"
  3.91  /photos/2021/IMG_2041.jpg
  3.40  /photos/2019/ete/P1010332.jpg
```

- **Des phrases dans de nombreuses langues**, plusieurs conditions à la fois, des exclusions, des dates.
- **Photos ressemblantes, copies probables** (réduites, recompressées, retouchées, retournées) et tri dans les catégories de votre choix.
- **Privé** : ni compte, ni réseau une fois le modèle en place. Les photos sont seulement lues ; rien n'est déplacé ni effacé.
- **Petit** : environ 400 lignes de Python et un fichier SQLite. Ni `transformers`, ni base de vecteurs.

Le modèle est [SigLIP 2](https://huggingface.co/google/siglip2-so400m-patch16-384) de Google (Apache-2.0), calculé avec PyTorch par un code écrit ici.

## Installer

Python 3.10 ou plus récent. Pour une carte NVIDIA, installer d'abord PyTorch comme l'indique [pytorch.org](https://pytorch.org/get-started/locally/) ; sinon, la ligne ci-dessous installe la version par défaut.

```
git clone https://github.com/Ruru-1304/ruru-photo-search
cd ruru-photo-search
pip install ".[torch]" huggingface_hub
hf download google/siglip2-so400m-patch16-384 model.safetensors tokenizer.json --revision dd658faa --local-dir siglip2
```

Le modèle pèse 4,5 Go. Une moitié sert aux photos, l'autre aux phrases. L'indexation occupe environ 2 Go de mémoire vidéo.

## Utiliser

```
ruru-photo-search index /photos                          # plus tard : seulement le nouveau ou le modifié
ruru-photo-search search "un gâteau d'anniversaire" "des enfants"   # les deux à la fois
ruru-photo-search search "la mer" --not "un bateau" --after 2020-06-01 --before 2020-09-30
ruru-photo-search similar /photos/une.jpg
ruru-photo-search duplicates
ruru-photo-search sort --template "une photo de {}" document paysage personne
ruru-photo-search errors                                 # fichiers illisibles
```

`--db` choisit le fichier d'index et `--model` le dossier du modèle (ou la variable `RURU_SIGLIP`). Ces options se placent avant la commande : `ruru-photo-search --db vacances.sqlite search "la neige"`. Les fichiers HEIC et RAW ne sont pas lus.

Depuis Python :

```python
from ruru_photo_search import Library
from ruru_photo_search.siglip import Inputs, Siglip

inputs = Inputs("siglip2")
library = Library("photos.sqlite", lambda tower: Siglip(tower, inputs))
library.index("/photos")
print(library.search(["une voiture rouge"], unwanted=["un camion"], n=5))
```

`Library` accepte tout moteur qui transforme images et phrases en vecteurs unitaires. [ruru-atelier](https://github.com/Ruru-1304/ruru-atelier) en fournit un qui tourne sur une PlayStation 4.

## Mesures

| Matériel | Par photo |
|---|---|
| GeForce RTX 2060, 6 Go | 0,04 s |
| Processeur de bureau | 1,7 s |
| PlayStation 4 (ruru-atelier) | 0,87 s |

| Sur des photos publiques | Résultat |
|---|---|
| 8 900 photos, phrase française qui décrit l'une d'elles | première : 71 %, parmi les dix premières : 94 % |
| 500 photos, phrase française | première : 92 %, parmi les dix premières : 100 % |
| 500 photos, phrase anglaise | première : 81 %, parmi les dix premières : 98 % |
| Deux objets à la fois (« un chien et un vélo ») | **36 % de résultats justes** |
| Copies réduites, recompressées, retouchées, retournées ou avec du texte ajouté | 250 trouvées sur 250 |
| Copies recadrées | **24 trouvées sur 50** |

Les photos : COCO val2017 et Crossmodal-3600, dont les légendes servent de phrases. Les chiffres sur 8 900 photos viennent du moteur PS4, avec le même modèle et presque les mêmes vecteurs : cosinus de 0,9998 (médiane) et 0,996 (pire cas) avec celui-ci sur les mêmes photos. Les phrases françaises et anglaises n'ont pas les mêmes auteurs : leurs deux lignes ne comparent pas les langues.

## Limites

- Les notes sont relatives à votre photothèque : chercher ce que vous n'avez pas donne quand même des résultats.
- Le modèle compte mal, lit mal le texte et confond gauche et droite. Il manque souvent les petits objets.
- `duplicates` signale aussi des paires qui sont deux prises d'une même scène : 60 paires sur 8 900 photos. Regardez avant d'effacer.
- Les dates viennent des métadonnées de la photo (EXIF). Une recherche par date écarte les photos sans date.
- Tout est comparé d'un coup en mémoire : à l'aise avec des dizaines de milliers de photos, non essayé au-delà de 8 900.

## Vie privée

L'index contient les chemins de vos photos, leurs dates et des vecteurs qui disent ce qu'elles montrent : **protégez-le comme les photos.** Ce projet ne reconnaît pas les personnes, et SigLIP 2 n'est pas fait pour cela. Si vous indexez des photos d'autres personnes hors d'un usage privé, le droit des données personnelles, dont le RGPD, s'applique à vous.

## Tests

`python -m unittest discover tests` ne demande ni le modèle ni PyTorch.

Écrit avec l'aide d'un assistant d'IA (Claude).

## Licence

[MIT](LICENSE). Le modèle et les bibliothèques gardent la leur : [NOTICE.md](NOTICE.md).
