"""SigLIP 2 (so400m, patch 16, 384 px) without `transformers`: photos and sentences become comparable vectors.

`Weights`, the layer functions and `Inputs` need only numpy, so that another engine can use the same weights and inputs.
`Siglip` runs them with PyTorch, on a graphics card or on the processor."""
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

WIDTH, HEADS, HEAD_DIM, BLOCKS = 1152, 16, 72, 27
SIDE, PATCHES, WORDS = 384, 576, 64
PIXELS = 16 * 16 * 3


class Weights:
    """Tensors of a float32 .safetensors file, read from the disk when they are asked for."""

    def __init__(self, file):
        self.data = np.memmap(file, np.uint8, "r")
        n, = struct.unpack("<Q", self.data[:8].tobytes())
        self.tensors, self.start = json.loads(self.data[8:8 + n].tobytes()), 8 + n

    def __call__(self, name):
        t = self.tensors[name]
        if t["dtype"] != "F32":
            raise ValueError(f"{name} is {t['dtype']}: this program reads the float32 file")
        a, b = t["data_offsets"]
        return self.data[self.start + a:self.start + b].view(np.float32).reshape(t["shape"])


def _pairs(w, names):
    return {f"{short}.{kind}": w(f"{long}.{kind}") for short, long in names.items() for kind in ("weight", "bias")}


def block(w, tower, i):
    """One transformer block of the "vision" or "text" tower, with query, key and value in one matrix."""
    p = f"{tower}_model.encoder.layers.{i}."
    qkv = {f"qkv.{kind}": np.concatenate([w(f"{p}self_attn.{q}_proj.{kind}") for q in "qkv"]) for kind in ("weight", "bias")}
    return qkv | _pairs(w, {"proj": p + "self_attn.out_proj", "n1": p + "layer_norm1", "n2": p + "layer_norm2",
                            "fc1": p + "mlp.fc1", "fc2": p + "mlp.fc2"})


def vision_head(w):
    """A learned question looks at the 576 patches. The question never changes, so it goes into the bias."""
    h = "vision_model.head."
    weight, bias = w(h + "attention.in_proj_weight").copy(), w(h + "attention.in_proj_bias").copy()
    bias[:WIDTH] += weight[:WIDTH] @ w(h + "probe")[0, 0]
    weight[:WIDTH] = 0
    return {"qkv.weight": weight, "qkv.bias": bias} | _pairs(w, {
        "n1": "vision_model.post_layernorm", "proj": h + "attention.out_proj", "n2": h + "layernorm",
        "fc1": h + "mlp.fc1", "fc2": h + "mlp.fc2"})


def text_head(w):
    return _pairs(w, {"n1": "text_model.final_layer_norm", "proj": "text_model.head"})


class Inputs:
    """What goes into the first block: the embedded patches of a photo, or the embedded words of a sentence."""

    def __init__(self, folder):
        from tokenizers import Tokenizer
        folder = Path(folder)
        self.weights = w = Weights(folder / "model.safetensors")
        t = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer = t.compile() if hasattr(t, "compile") else t      # tokenizers 1.0 encodes with a compiled copy
        self.patch_weight = w("vision_model.embeddings.patch_embedding.weight").reshape(WIDTH, PIXELS).T.copy()
        self.patch_bias = w("vision_model.embeddings.patch_embedding.bias")
        self.patch_positions = w("vision_model.embeddings.position_embedding.weight")

    def patches(self, image):
        """[576, 768] bytes, channel by channel in each patch."""
        x = np.asarray(image.convert("RGB").resize((SIDE, SIDE), Image.BILINEAR))
        return x.reshape(24, 16, 24, 16, 3).transpose(0, 2, 4, 1, 3).reshape(PATCHES, PIXELS)

    def photo(self, image):
        return (self.patches(image).astype(np.float32) / 127.5 - 1) @ self.patch_weight + self.patch_bias + self.patch_positions

    def words(self, sentence):
        """Lower case, then the end mark (1), then 0 up to 64 words: the form the model was trained with."""
        # (the file asks for padding: its 0s are dropped with the other marks)
        ids = [i for i in self.tokenizer.encode(sentence.lower()).ids if i not in (0, 1, 2)][:WORDS - 1] + [1]
        return ids + [0] * (WORDS - len(ids))

    def sentence(self, sentence):
        table = self.weights("text_model.embeddings.token_embedding.weight")
        return np.asarray(table[self.words(sentence)]) + self.weights("text_model.embeddings.position_embedding.weight")


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Siglip:
    """`Siglip("vision", inputs)(images)` or `Siglip("text", inputs)(sentences)` -> unit vectors [n, 1152], float32."""

    def __init__(self, tower, inputs, device=None, batch=16):
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tower, self.inputs, self.device, self.batch = tower, inputs, device, batch
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        put = lambda d: {k: torch.from_numpy(np.array(v)).to(device, self.dtype) for k, v in d.items()}
        self.blocks = [put(block(inputs.weights, tower, i)) for i in range(BLOCKS)]
        self.head = put(vision_head(inputs.weights) if tower == "vision" else text_head(inputs.weights))

    def __call__(self, things):
        import torch
        with torch.inference_mode():
            return unit(np.concatenate([self._run(things[i:i + self.batch]) for i in range(0, len(things), self.batch)]))

    def _run(self, things):
        import torch
        import torch.nn.functional as F
        linear = lambda x, d, k: F.linear(x, d[k + ".weight"], d[k + ".bias"])
        norm = lambda x, d, k: F.layer_norm(x, (WIDTH,), d[k + ".weight"], d[k + ".bias"], 1e-6)
        mlp = lambda x, d: linear(F.gelu(linear(x, d, "fc1"), approximate="tanh"), d, "fc2")

        def attention(x, d, queries=None):
            q, k, v = linear(x, d, "qkv").unflatten(-1, (3, HEADS, HEAD_DIM)).permute(2, 0, 3, 1, 4)
            return linear(F.scaled_dot_product_attention(q[:, :, :queries], k, v).transpose(1, 2).flatten(2), d, "proj")

        embed = self.inputs.photo if self.tower == "vision" else self.inputs.sentence
        x = torch.from_numpy(np.stack([embed(t) for t in things])).to(self.device, self.dtype)
        for d in self.blocks:
            x = x + attention(norm(x, d, "n1"), d)
            x = x + mlp(norm(x, d, "n2"), d)
        d = self.head
        if self.tower == "vision":
            y = attention(norm(x, d, "n1"), d, 1)[:, 0]
            y = y + mlp(norm(y, d, "n2"), d)
        else:
            y = linear(norm(x, d, "n1")[:, -1], d, "proj")
        return y.float().cpu().numpy()
