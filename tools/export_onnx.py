"""Turns the fine-tuned T5 checkpoint into two small ONNX files, so the app runs without PyTorch.

encoder.onnx   reads the text once
decoder.onnx   writes the summary one word piece at a time, remembering what it already worked out
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from transformers import T5ForConditionalGeneration

source, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
t5 = T5ForConditionalGeneration.from_pretrained(source, attn_implementation="eager").eval()
LAYERS, HEADS, SIZE = t5.config.num_decoder_layers, t5.config.num_heads, t5.config.d_kv
MAX_OUT = 200


def heads(x):
    return x.view(x.shape[0], -1, HEADS, SIZE).transpose(1, 2)


def attend(q, k, v, bias):
    return ((q @ k.transpose(2, 3) + bias).softmax(-1) @ v).transpose(1, 2).reshape(q.shape[0], -1, HEADS * SIZE)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.dec = t5.encoder, t5.decoder

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        cross = [b.layer[1].EncDecAttention for b in self.dec.block]
        return torch.stack([torch.stack([heads(a.k(h)), heads(a.v(h))]) for a in cross])


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.t5 = t5
        first = t5.decoder.block[0].layer[0].SelfAttention
        distance = torch.arange(MAX_OUT)
        far = 16 + (torch.log(distance.clamp(min=1) / 16) / math.log(128 / 16) * 16).long()
        bucket = torch.where(distance < 16, distance, far.clamp(max=31))
        self.register_buffer("near", first.relative_attention_bias(bucket).detach())  # one number per distance and head

    def forward(self, ids, mask, cross, past):
        x = self.t5.shared(ids)
        t = past.shape[4]
        bias = self.near[: t + 1].flip(0).T[None, :, None, :]
        hide = (1.0 - mask[:, None, None, :].to(x.dtype)) * -1e9
        now = []
        for i, block in enumerate(self.t5.decoder.block):
            me, src, ff = block.layer
            a, y = me.SelfAttention, me.layer_norm(x)
            k, v = torch.cat([past[i, 0], heads(a.k(y))], 2), torch.cat([past[i, 1], heads(a.v(y))], 2)
            now.append(torch.stack([k, v]))
            x = x + a.o(attend(heads(a.q(y)), k, v, bias))
            c, y = src.EncDecAttention, src.layer_norm(x)
            x = x + c.o(attend(heads(c.q(y)), cross[i, 0], cross[i, 1], hide))
            x = x + ff.DenseReluDense.wo(ff.DenseReluDense.wi(ff.layer_norm(x)).relu())
        x = self.t5.decoder.final_layer_norm(x) * self.t5.config.d_model**-0.5
        return self.t5.lm_head(x)[:, -1], torch.stack(now)


ids = torch.randint(3, 3000, (2, 11))
mask = torch.ones_like(ids)
mask[1, 8:] = 0
enc, dec = Encoder(), Decoder()
with torch.no_grad():
    cross = enc(ids, mask)
    past = torch.zeros(LAYERS, 2, 2, HEADS, 0, SIZE)
    words = torch.randint(3, 3000, (2, 6))
    want = t5(input_ids=ids, attention_mask=mask, decoder_input_ids=words).logits
    for i in range(6):
        got, past = dec(words[:, i : i + 1], mask, cross, past)
        assert torch.allclose(got, want[:, i], atol=2e-3), (i, (got - want[:, i]).abs().max())
print("same answers as the original model")

one = {0: "batch", 1: "length"}
torch.onnx.export(enc, (ids, mask), out / "e.onnx", input_names=["ids", "mask"], output_names=["cross"],
                  dynamic_axes={"ids": one, "mask": one, "cross": {2: "batch", 4: "length"}}, opset_version=17, dynamo=False)
torch.onnx.export(dec, (words[:, :1], mask, cross, past), out / "d.onnx", input_names=["ids", "mask", "cross", "past"], output_names=["logits", "now"],
                  dynamic_axes={"ids": {0: "batch"}, "mask": one, "cross": {2: "batch", 4: "length"}, "past": {2: "batch", 4: "done"}, "logits": {0: "batch"}, "now": {2: "batch", 4: "done1"}},
                  opset_version=17, dynamo=False)
for a, b in (("e", "encoder"), ("d", "decoder")):
    # reduce_range: without it, sums overflow on servers whose processor has no VNNI, and the summary turns into nonsense.
    quantize_dynamic(out / f"{a}.onnx", out / f"{b}.onnx", weight_type=QuantType.QInt8, per_channel=True, reduce_range=True, op_types_to_quantize=["MatMul", "Gather"])
    print(b, round((out / f"{a}.onnx").stat().st_size / 1e6), "MB to", round((out / f"{b}.onnx").stat().st_size / 1e6), "MB")
