# Copyright (c) 2026 Ahmed Seada
# Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

"""The reference for the shared speech layers: small random weights through torch and transformers (nothing downloaded).

    python tools/audio/make_speech_layers.py tests/Idrak.Tests/data/audio/speech-layers

conformer.safetensors    a Conformer block (transformers' ParakeetEncoderBlock: relative attention, two half feed-forwards,
                         batch normalization): its weights, inputs, each sequence alone, and one training step's gradients
transducer-*.safetensors a prediction and a joint network (transformers' ParakeetForRNNT and ParakeetForTDT) and an encoder's
                         output, with the greedy decoding of `generate`
tables.safetensors       split residual code tables (transformers' MimiSplitResidualVectorQuantizer), codes and features
activations.safetensors  the Snake activations (DAC's Snake1d, Qwen3-Omni's SnakeBeta) and the normalizations by a style
                         (torch's layer_norm and instance_norm, scaled and shifted)
"""

import json
import os
import sys

import torch
import transformers
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import MimiConfig, ParakeetEncoderConfig, ParakeetRNNTConfig, ParakeetTDTConfig
from transformers.models.dac.modeling_dac import Snake1d
from transformers.models.mimi.modeling_mimi import MimiSplitResidualVectorQuantizer
from transformers.models.parakeet.modeling_parakeet import (
    ParakeetEncoderBlock, ParakeetEncoderModelOutput, ParakeetEncoderRelPositionalEncoding, ParakeetForRNNT, ParakeetForTDT)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeSnakeBeta

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.use_deterministic_algorithms(True)
cases = {"torch": torch.__version__, "transformers": transformers.__version__}


def draw(module, generator, std):
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * std)


def save(name, tensors):
    save_file({k: v.detach().contiguous().clone() for k, v in tensors.items()}, os.path.join(out, name + ".safetensors"))


# ---------------------------------------------------------------------------------------------------- the Conformer block
g = torch.Generator().manual_seed(3101)
config = ParakeetEncoderConfig(hidden_size=16, num_attention_heads=4, intermediate_size=24, conv_kernel_size=5, dropout=0.0, activation_dropout=0.0,
                               attention_dropout=0.0, layerdrop=0.0)
config._attn_implementation = "eager"
block = ParakeetEncoderBlock(config, 0)
draw(block, g, 0.35)
with torch.no_grad():
    block.conv.norm.running_mean.copy_(torch.randn(16, generator=g) * 0.2)
    block.conv.norm.running_var.copy_(torch.rand(16, generator=g) + 0.5)
positions = ParakeetEncoderRelPositionalEncoding(config)
block.eval()
lengths = [11, 6, 1]
x = torch.randn(3, 11, 16, generator=g)
tensors = {"block." + k: v.clone() for k, v in block.state_dict().items() if not k.endswith("num_batches_tracked")}
tensors["x"] = x
with torch.no_grad():
    for n, length in enumerate(lengths):
        alone = x[n:n + 1, :length]
        tensors[f"attention.{n}"] = block.self_attn(alone, positions(alone))[0][0]
        tensors[f"output.{n}"] = block(alone, None, positions(alone))[0]
    # The padded batch gives each sequence the same, by the reference's own mask.
    keep = torch.arange(11)[None] < torch.tensor(lengths)[:, None]
    mask = (keep[:, None, :] & keep[:, :, None])[:, None]
    together = block(x, mask, positions(x))
    for n, length in enumerate(lengths):
        assert torch.allclose(together[n, :length], tensors[f"output.{n}"], atol=2e-5), n
block.train()
y = x[:2, :7].clone().requires_grad_()
weights = torch.randn(2, 7, 16, generator=g)
trained = block(y, None, positions(y))
(trained * weights).sum().backward()
tensors |= {"train.x": y, "train.weights": weights, "train.output": trained, "train.grad.x": y.grad}
tensors |= {"train.grad." + k: p.grad for k, p in block.named_parameters()}
tensors |= {"train.running_mean": block.conv.norm.running_mean, "train.running_var": block.conv.norm.running_var}
save("conformer", tensors)
cases["conformer"] = {"width": 16, "heads": 4, "feed_forward": 24, "kernel": 5, "lengths": lengths}


# ---------------------------------------------------------------------------------------------------- the transducers
def transducer(name, model_type, config, seed, blank_bias, duration_bias, max_zero):
    g = torch.Generator().manual_seed(seed)
    model = model_type(config).eval()
    draw(model.decoder, g, 1.5)
    draw(model.joint, g, 1.0)
    lengths = [24, 17, 5, 1]
    encoded = torch.randn(4, 24, 8, generator=g) * 1.5
    with torch.no_grad():
        model.joint.head.bias[config.blank_token_id] += blank_bias
        if duration_bias is not None:
            model.joint.head.bias[config.vocab_size:] += torch.tensor(duration_bias)
    keep = torch.arange(24)[None] < torch.tensor(lengths)[:, None]
    model.get_audio_features = lambda **_: ParakeetEncoderModelOutput(last_hidden_state=encoded, pooler_output=encoded, attention_mask=keep)
    result = model.generate(torch.zeros(4, 24 * 8, 80), max_new_tokens=400, decoder_start_token_id=config.blank_token_id, do_sample=False,
                            suppress_tokens=[*range(config.vocab_size, model.joint.head.out_features)] or None)   # a duration is no label
    readings = []
    for n, length in enumerate(lengths):
        at, labels, steps, durations, zero = 0, [], [], [], 0
        for token, on in zip(result.sequences[n, 1:].tolist(), result.durations[n, 1:].tolist()):
            if at >= length:
                break
            if token != config.blank_token_id:
                labels.append(token)
                steps.append(at)
                durations.append(on)
                zero = zero + 1 if on == 0 else 0
                assert zero <= max_zero, f"{name}: sequence {n} stays at a step for {zero} labels"
            at += on
        assert at >= length, f"{name}: sequence {n} ended at {at} of {length}"
        readings.append({"labels": labels, "steps": steps, "durations": durations})
    print(name, [(len(r["labels"]), r["labels"][:12]) for r in readings])
    save(name, {k: v for k, v in model.state_dict().items() if k.startswith(("decoder.", "joint."))} | {"encoded": encoded})
    cases[name] = {"lengths": lengths, "blank": config.blank_token_id, "vocab": config.vocab_size, "width": 8, "layers": config.num_decoder_layers,
                   "max_symbols": config.max_symbols_per_step, "durations": list(getattr(config, "durations", [])), "readings": readings}


small = dict(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=8)
transducer("transducer", ParakeetForRNNT, ParakeetRNNTConfig(vocab_size=12, decoder_hidden_size=8, num_decoder_layers=2, blank_token_id=11, pad_token_id=11,
                                                             max_symbols_per_step=3, encoder_config=small), 43, 1.0, None, 3)
transducer("transducer-durations", ParakeetForTDT, ParakeetTDTConfig(vocab_size=12, decoder_hidden_size=8, num_decoder_layers=1, blank_token_id=11, pad_token_id=11,
                                                                     durations=[0, 1, 2, 3], encoder_config=small), 13, 0.0, [0.5, 0.5, 0.0, 0.0], 9)

# ---------------------------------------------------------------------------------------------------- the code tables
g = torch.Generator().manual_seed(3301)
config = MimiConfig(codebook_size=16, codebook_dim=6, vector_quantization_hidden_dimension=6, hidden_size=10, num_quantizers=5, num_semantic_quantizers=2)
tables = MimiSplitResidualVectorQuantizer(config).eval()
draw(tables, g, 0.5)
tensors = {}
for group, part in (("first", tables.semantic_residual_vector_quantizer), ("rest", tables.acoustic_residual_vector_quantizer)):
    for i, layer in enumerate(part.layers):
        layer.codebook.embed_sum.copy_(torch.randn(16, 6, generator=g) * 0.8 ** i)
        layer.codebook.cluster_usage.copy_(torch.rand(16, generator=g) + 0.5)
        layer.codebook._embed = None
        tensors[f"{group}.tables.{i}"] = layer.codebook.embed
    tensors[f"{group}.input.weight"] = part.input_proj.weight
    tensors[f"{group}.output.weight"] = part.output_proj.weight
codes = torch.randint(0, 16, (2, 5, 9), generator=g)
features = torch.randn(2, 10, 9, generator=g)
with torch.no_grad():
    tensors |= {"decoded": tables.decode(codes), "decoded3": tables.decode(codes[:, :3]), "features": features}
    written = tables.encode(features).permute(1, 2, 0)
save("tables", tensors)
cases["tables"] = {"codes": codes.permute(0, 2, 1).flatten().tolist(), "written": written.flatten().tolist(), "batch": 2, "steps": 9}

# ---------------------------------------------------------------------------------------------------- Snake and the style norms
g = torch.Generator().manual_seed(3401)
x = (torch.randn(2, 6, 13, generator=g) * 2).requires_grad_()
weights = torch.randn(2, 6, 13, generator=g)
tensors = {"x": x, "weights": weights}
one, two = Snake1d(6), Qwen3OmniMoeSnakeBeta(6)
with torch.no_grad():
    one.alpha.copy_(torch.rand(1, 6, 1, generator=g) * 2 + 0.3)
    two.alpha.copy_(torch.randn(6, generator=g) * 0.5)
    two.beta.copy_(torch.randn(6, generator=g) * 0.5)
for name, layer in (("one", one), ("two", two)):
    x.grad = None
    y = layer(x)
    (y * weights).sum().backward()
    tensors |= {f"{name}.output": y, f"{name}.grad.x": x.grad.clone()}
    tensors |= {f"{name}.{k}": p for k, p in layer.named_parameters()} | {f"{name}.grad.{k}": p.grad for k, p in layer.named_parameters()}

style = torch.randn(2, 5, generator=g).requires_grad_()
fc = torch.nn.Linear(5, 12)
draw(fc, g, 0.4)
for name in ("layer", "instance"):
    x.grad = style.grad = fc.weight.grad = fc.bias.grad = None
    gamma, beta = fc(style).chunk(2, dim=1)
    if name == "layer":
        y = (1 + gamma[:, None]) * F.layer_norm(x.transpose(1, 2), (6,), eps=1e-5) + beta[:, None]
        (y * weights.transpose(1, 2)).sum().backward()
    else:
        y = (1 + gamma[:, :, None]) * F.instance_norm(x, eps=1e-5) + beta[:, :, None]
        (y * weights).sum().backward()
    tensors |= {f"{name}.output": y, f"{name}.grad.x": x.grad.clone(), f"{name}.grad.style": style.grad.clone(), f"{name}.grad.weight": fc.weight.grad.clone()}
tensors |= {"style": style, "fc.weight": fc.weight, "fc.bias": fc.bias}
save("activations", tensors)

with open(os.path.join(out, "cases.json"), "w", newline="\n") as f:
    json.dump(cases, f, indent=1)
    f.write("\n")
