"""CUDA checks for the hybrid family: FlexAttention and fla's KDA kernel.

Compiled FlexAttention with the document-causal block mask must stay close to fp64
softmax attention (outputs, log-sum-exp and all input gradients, including through
the log-sum-exp) and work inside torch.compile. fla's chunked KDA must match
kda_reference within TF32 tolerance, and a small hybrid model is timed with fla
inside and outside the compiled graph. A small byte-level H-Net, compiled in bf16,
must match its fp64 CPU reference and keep documents isolated. CUDA-graph decoding
(generate.py, kernels/decode.cu) must continue prefilled prompts with the full
forward pass's logits, across documents, and batch rows exactly as one row at a
time; its 720M bf16 throughput is timed. Run on one GPU through
model_hybrid.modal_checks; returns a JSON-serializable dict and raises on any
mismatch.
"""

import time
from itertools import pairwise

import torch
from model_hybrid import hnet, kda, model
from model_hybrid.documents import document_ids, document_positions

EOS = 2
# bf16 rounding of attention outputs and gradients of unit-scale inputs.
TOLERANCE = {torch.float32: 2e-3, torch.bfloat16: 0.1}


def packed(batch, length, ends):
    tokens = torch.randint(3, 100, (batch, length), device="cuda")
    for row, positions in enumerate(ends):
        tokens[row, positions] = EOS
    return model.DocumentMask(document_ids(tokens, EOS))


def max_error(actual, expected):
    return (actual.double() - expected.double()).abs().max().item()


def against_reference(dtype, batch, heads, kv_heads, length, width, ends):
    torch.manual_seed(length + width)
    tensors = [
        torch.randn(batch, h, length, width, device="cuda").to(dtype).requires_grad_()
        for h in (heads, kv_heads, kv_heads)
    ]
    mask = packed(batch, length, ends)
    out, lse = model.attend(*tensors, mask)
    dout = torch.randn_like(out)
    dlse = torch.randn_like(lse)
    grads = torch.autograd.grad((out * dout).sum() + (lse * dlse).sum(), tensors)
    leaves = [t.detach().double().requires_grad_() for t in tensors]
    fp64, fp64_lse = model.reference_attention(*leaves, mask.dense())
    objective = (fp64 * dout.double()).sum() + (fp64_lse * dlse.double()).sum()
    fp64_grads = torch.autograd.grad(objective, leaves)
    errors = {
        "out": max_error(out, fp64),
        "lse": max_error(lse, fp64_lse),
        **{f"d{n}": max_error(a, b) for n, a, b in zip("qkv", grads, fp64_grads, strict=True)},
    }
    if max(errors.values()) > TOLERANCE[dtype]:
        raise AssertionError(f"FlexAttention differs from fp64 attention: {errors}")
    return {"shape": [batch, heads, kv_heads, length, width], "vs_fp64": errors}


def softmax_gradient_against_reference():
    """Our CUDA softmax-gradient kernel against fp64 PyTorch, aligned and unaligned rows."""
    from model_hybrid.softmax_kernel import softmax_gradient_

    results = {}
    for dtype, vocab in (
        (torch.float32, 5001),
        (torch.float32, 154_880),
        (torch.bfloat16, 154_880),
    ):
        torch.manual_seed(vocab)
        logits = (torch.randn(64, vocab, device="cuda") * 4).to(dtype)
        targets = torch.randint(0, vocab, (64,), device="cuda")
        targets[::5] = -100
        reference = logits.double()
        lse = reference.logsumexp(-1)
        expected = (reference - lse[:, None]).exp() * (1 + 2 * 1e-4 * lse)[:, None]
        rows = torch.arange(64, device="cuda")
        valid = targets != -100
        expected[rows[valid], targets[valid]] -= 1
        expected[~valid] = 0
        actual = logits.clone()
        got_lse, got_target = softmax_gradient_(actual, targets, 1e-4)
        errors = {
            "lse": max_error(got_lse, lse),
            "target_logit": max_error(got_target, reference[rows, targets.clamp_min(0)]),
            "gradient": max_error(actual, expected),
        }
        limit = 1e-5 if dtype == torch.float32 else 4e-3
        if errors["lse"] > 1e-4 or errors["target_logit"] > 0 or errors["gradient"] > limit:
            raise AssertionError(f"softmax gradient kernel mismatch ({dtype}, {vocab}): {errors}")
        results[f"{str(dtype).split('.')[-1]}_{vocab}"] = errors
    return results


def fused_loss_against_autograd():
    """Fused output-layer loss (CUDA gradient kernel) against the chunked autograd loss."""
    from model_hybrid.fused_loss import fused_cross_entropy

    torch.manual_seed(6)
    hidden = torch.randn(4096, 1536, device="cuda", requires_grad=True)
    weight = (torch.randn(154_880, 1536, device="cuda") * 0.02).requires_grad_()
    labels = torch.randint(0, 154_856, (4096,), device="cuda")
    labels[::7] = -100
    loss, ce, z = fused_cross_entropy(hidden, weight, labels, 1e-4, 2048)
    fused = torch.autograd.grad(loss, (hidden, weight))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected_ce, expected_z = model.chunked_cross_entropy(hidden, weight, labels, 2048)
    reference = torch.autograd.grad(expected_ce + 1e-4 * expected_z, (hidden, weight))
    errors = {
        "ce_relative": abs(ce.item() - expected_ce.item()) / expected_ce.item(),
        "z_relative": abs(z.item() - expected_z.item()) / expected_z.item(),
        **{
            f"grad_{n}_relative": max_error(a, b) / b.abs().max().item()
            for n, a, b in zip(("hidden", "weight"), fused, reference, strict=True)
        },
    }
    if max(errors.values()) > 2e-2:
        raise AssertionError(f"Fused loss disagrees with autograd: {errors}")
    return errors


def output_gradient_against_reference():
    from model_hybrid.output_gradient import accumulate_output_gradient_

    torch.manual_seed(121)
    results = []
    compiled = torch.compile(accumulate_output_gradient_)
    for rows, vocab, width in [(7, 31, 17), (2048, 4096, 128), (257, 154880, 1536)]:
        grad = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16) * 0.02
        hidden = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16) * 0.02
        destination = torch.randn(vocab, width, device="cuda") * 0.01
        expected = destination.clone()
        for operation in (accumulate_output_gradient_, compiled, compiled):
            expected += torch.mm(grad.T, hidden, out_dtype=torch.float32)
            operation(destination, grad, hidden)
            torch.testing.assert_close(destination, expected, rtol=1e-4, atol=2e-5)
        results.append(
            {"shape": [rows, vocab, width], "max_absolute_error": max_error(destination, expected)}
        )
    return results


def compiled_model():
    torch.manual_seed(1)
    # Full attention only, so this isolates the compiled FlexAttention path.
    config = model.HybridConfig(
        vocab_size=512,
        eos_id=EOS,
        block_size=256,
        n_layer=2,
        n_embd=256,
        n_head=4,
        n_kv_head=2,
        head_dim=64,
        layer_pattern=("full",),
        mtp=False,
    )
    lm = model.HybridLM(config).cuda()
    compiled = torch.compile(lm)
    b = torch.randint(3, 512, (1, 100), device="cuda")
    first = torch.cat((torch.randint(3, 512, (1, 155), device="cuda"), b), 1)
    first[0, 154] = EOS
    second = torch.cat((torch.randint(3, 512, (1, 99), device="cuda"), b), 1)
    second[0, 98] = EOS
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = compiled(first)[0, 155:]
        c = compiled(second)[0, 99:]
        labels = torch.randint(0, 512, first.shape, device="cuda")
        losses = compiled(first, labels)
    losses["loss"].backward()
    if not all(torch.isfinite(p.grad).all() for p in lm.parameters()):
        raise AssertionError("Non-finite gradients in the compiled model")
    return {"isolation_max_logit_error_bf16": max_error(a, c), "loss": losses["loss"].item()}


def timing(batch=8, heads=12, kv_heads=4, length=4096, width=128, documents=1):
    """Forward and forward+backward milliseconds: FlexAttention vs PyTorch causal SDPA."""
    q = torch.randn(batch, heads, length, width, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, kv_heads, length, width, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    ends = [list(range(length // documents - 1, length - 1, length // documents))] * batch
    mask = packed(batch, length, ends)
    leaves = [t.requires_grad_() for t in (q, k, v)]

    def flex():
        return model.attend(*leaves, mask)[0]

    def sdpa():
        return torch.nn.functional.scaled_dot_product_attention(
            *leaves, is_causal=True, enable_gqa=True
        )

    result = {"shape": [batch, heads, kv_heads, length, width], "documents": documents}
    for name, function in (("flex", flex), ("sdpa_causal_one_document", sdpa)):
        for mode in ("forward", "forward_backward"):

            def step(function=function, mode=mode):
                out = function()
                if mode == "forward_backward":
                    out.backward(torch.ones_like(out))

            for _ in range(2):
                step()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                step()
            torch.cuda.synchronize()
            result[f"{name}_{mode}_ms"] = (time.perf_counter() - start) * 200
    return result


def kda_against_reference(dtype, tolerance):
    torch.manual_seed(2)
    batch, length, heads, width = 2, 512, 4, 128

    def leaf(*shape):
        return torch.randn(*shape, device="cuda").to(dtype).requires_grad_()

    q, k, v = (leaf(batch, length, heads, width) for _ in range(3))
    g, beta = leaf(batch, length, heads, width), leaf(batch, length, heads)
    A_log = torch.empty(heads, device="cuda").uniform_(1, 16).log().requires_grad_()
    dt_bias = (torch.randn(heads * width, device="cuda") - 4).requires_grad_()
    tokens = torch.randint(3, 100, (batch, length), device="cuda")
    tokens[0, [63, 64, 300]] = EOS
    tokens[1, 200] = EOS
    documents = document_ids(tokens, EOS)
    inputs = (q, k, v, g, beta, A_log, dt_bias)
    upstream = torch.randn(batch, length, heads, width, device="cuda")

    def run(function, last):
        output = function(*inputs, last)
        return output, torch.autograd.grad((output.float() * upstream).sum(), inputs)

    fla_out, fla_grads = run(kda.kda_kernel, documents)
    ref_out, ref_grads = run(kda.kda_reference, document_positions(documents))
    names = ("q", "k", "v", "g", "beta", "A_log", "dt_bias")
    errors = {
        "output": max_error(fla_out, ref_out) / ref_out.float().abs().max().item(),
        **{
            f"grad_{name}": max_error(a, b) / max(b.float().abs().max().item(), 1e-6)
            for name, a, b in zip(names, fla_grads, ref_grads, strict=True)
        },
    }
    if max(errors.values()) > tolerance:
        raise AssertionError(f"KDA kernel mismatch for {dtype}: {errors}")
    return {"relative_max_error": errors}


def compile_boundary_timing(rounds=3, steps=10):
    """bf16 training-step time of a small compiled hybrid model, fla inside or outside.

    Both variants compile and warm up (including fla's autotuning) before any
    timing; timing rounds then alternate between them.
    """
    torch.manual_seed(3)
    config = model.HybridConfig(
        vocab_size=4096,
        eos_id=EOS,
        block_size=1024,
        n_layer=4,
        n_embd=512,
        n_head=4,
        n_kv_head=2,
        n_kda_head=4,
        mlp_hidden=1024,
    )
    lm = model.HybridLM(config).cuda()
    tokens = torch.randint(3, 4096, (4, 1024), device="cuda")
    tokens[:, 300] = EOS
    labels = torch.randint(0, 4096, tokens.shape, device="cuda")

    def variant(function):
        # Both compiled variants share one code cache, guarded on the kernel function.
        kda.kda_kernel = function
        compiled = torch.compile(lm)

        def step():
            kda.kda_kernel = function
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = compiled(tokens, labels)
            losses["loss"].backward()

        for _ in range(5):
            step()
        return step

    original = kda.kda_kernel
    try:
        steps_by_name = {
            "fla_outside_graph": variant(torch.compiler.disable(original)),
            "fla_inside_graph": variant(original),
        }
        times = {name: [] for name in steps_by_name}
        for _ in range(rounds):
            for name, step in steps_by_name.items():
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(steps):
                    step()
                torch.cuda.synchronize()
                times[name].append((time.perf_counter() - start) * 1000 / steps)
    finally:
        kda.kda_kernel = original
    return {f"{name}_step_ms": values for name, values in times.items()}


def hnet_against_reference():
    """Compiled bf16 H-Net on CUDA vs the same weights in fp64 on CPU; document isolation."""
    torch.manual_seed(3)
    main = {
        "n_layer": 4,
        "n_embd": 384,
        "n_head": 6,
        "n_kv_head": 2,
        "head_dim": 64,
        "mlp_hidden": 1024,
        "n_kda_head": 6,
    }
    config = hnet.HNetConfig(
        main=main,
        block_size=1024,
        outer_embd=256,
        outer_layers=2,
        outer_kda_head=4,
        outer_mlp_hidden=704,
        chunk_bucket=128,
    )
    lm = hnet.HNetLM(config).cuda()
    hnet.static_compilation(config)
    tokens = torch.randint(0, 256, (2, 1024), device="cuda")
    tokens[0, [100, 101, 700]] = hnet.BYTE_EOS
    labels = torch.roll(tokens, -1, 1)
    labels[:, -1] = -100
    compiled = torch.compile(lm)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        losses = compiled(tokens, labels)
    (losses["loss"] / losses["count"]).backward()
    if not all(torch.isfinite(p.grad).all() for p in lm.parameters()):
        raise AssertionError("Non-finite gradients in the compiled H-Net")
    reference = hnet.HNetLM(config).double()
    reference.load_state_dict({k: v.cpu().double() for k, v in lm.state_dict().items()})
    with torch.no_grad():
        expected = reference(tokens.cpu(), labels.cpu())
    loss = (losses["ce"] / losses["count"]).item()
    expected_loss = (expected["ce"] / expected["count"]).item()
    if abs(loss - expected_loss) > 0.02:
        raise AssertionError(f"H-Net loss {loss} differs from fp64 {expected_loss}")
    # Same document after a different predecessor, compiled, in bf16.
    tail = tokens[:1, 701:]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        alone = compiled(tail)[0].float()
        after = compiled(tokens[:1])[0, 701:].float()
    return {
        "loss_bf16": loss,
        "loss_fp64": expected_loss,
        "chunks_cuda": int(losses["chunks"]),
        "chunks_fp64": int(expected["chunks"]),
        "isolation_max_logit_error_bf16": max_error(alone, after),
    }


def decode_config(**overrides):
    settings = {
        "vocab_size": 256,
        "eos_id": EOS,
        "block_size": 512,
        "n_layer": 4,
        "n_embd": 256,
        "n_head": 4,
        "n_kv_head": 2,
        "head_dim": 128,
        "n_kda_head": 2,
        "mlp_hidden": 512,
        "layer_pattern": ("kda", "kda", "kda", "full"),
        "mtp": False,
    }
    return model.HybridConfig(**(settings | overrides))


def decode_against_forward():
    """CUDA-graph decoding against the full forward pass (fp32, TF32 in fla's KDA)."""
    from model_hybrid import generate

    torch.manual_seed(11)
    lm = model.HybridLM(decode_config()).cuda().eval()
    prompts = [[5, 9, 11, 4, 20, 6, 30, 31, 7], [7, 3], [12, 3, 30, 8]]
    # Decoded tokens, including EOS mid-way: rows 1 and 2 start new documents.
    following = [[17, 25, 40, 41], [21, EOS, 22, 23], [EOS, 8, 9, 10]]
    with torch.no_grad():
        logits, state = generate.prefill(lm, prompts, len(following[0]))
        steps = [logits.clone()]
        for i in range(len(following[0]) - 1):
            steps.append(state.step(torch.tensor([f[i] for f in following])).clone())
        error, scale = 0.0, 0.0
        for row, (prompt, after) in enumerate(zip(prompts, following, strict=True)):
            full = lm(torch.tensor([prompt + after], device="cuda"))[0].float()
            last = len(prompt) - 1
            for i, logit in enumerate(steps):
                error = max(error, max_error(logit[row], full[last + i]))
                scale = max(scale, full[last + i].abs().max().item())
    if error > 1e-2 * scale:
        raise AssertionError(f"decode logits differ from the forward pass by {error}")
    with torch.no_grad():
        batch = generate.generate_batch(lm, prompts, 12, (EOS,))
        alone = [list(generate.generate(lm, p, 12, (EOS,))) for p in prompts]
    if batch != alone:
        raise AssertionError("batched generation differs from one row at a time")
    # A decoder with spare slots (captured for a longer request) decodes the same.
    with torch.no_grad():
        lm.__dict__.pop("_decoders", None)
        generate.generate_batch(lm, prompts, 400, (EOS,))
        larger = next(iter(lm._decoders.values()))
        reused = generate.generate_batch(lm, prompts, 12, (EOS,))
        if len(lm._decoders) != 1 or next(iter(lm._decoders.values())) is not larger:
            raise AssertionError("a shorter request captured a new decoder")
    if reused != batch:
        raise AssertionError("a reused larger decoder generates differently")
    return {
        "max_logit_error": error,
        "max_logit": scale,
        "batched_matches_alone": True,
        "larger_decoder_matches": True,
    }


def decode_timing(rows=64, prompt=512, new_tokens=256):
    """Decode tokens/s of a randomly initialized 720M model in bf16 (no stop tokens)."""
    from model_hybrid import generate

    config = model.HybridConfig(vocab_size=154_880, eos_id=154_820, mlp_hidden=4224, mtp=False)
    lm = model.HybridLM(config).cuda().to(torch.bfloat16).eval()
    prompts = [list(range(1000 + r, 1000 + r + prompt)) for r in range(rows)]
    results = {}
    with torch.no_grad():
        logits, state = generate.prefill(lm, prompts, new_tokens)
        token = logits.argmax(-1)
        for _ in range(8):
            token = state.step(token).argmax(-1)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(new_tokens - 9):
            token = state.step(token).argmax(-1)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        results["step_ms"] = 1000 * seconds / (new_tokens - 9)
        results["tokens_per_second"] = rows * (new_tokens - 9) / seconds
        torch.cuda.synchronize()
        start = time.perf_counter()
        generate.generate_batch(lm, prompts, new_tokens, ())
        torch.cuda.synchronize()
        results["generate_batch_seconds"] = time.perf_counter() - start
    return {"rows": rows, "prompt": prompt, "new_tokens": new_tokens, **results}


def shared_metadata_check():
    """Compiled packed layouts and all parameter gradients versus per-layer offsets."""
    import copy

    import torch._inductor.config as inductor_config

    inductor_config.worker_start_method = "spawn"
    inductor_config.compile_threads = 2
    from model_hybrid import kda_wy

    kda_wy.install()
    torch.manual_seed(123)
    config = model.HybridConfig(
        vocab_size=512,
        eos_id=EOS,
        block_size=256,
        n_layer=3,
        n_embd=256,
        n_head=2,
        n_kv_head=1,
        head_dim=128,
        layer_pattern=("kda", "kda", "full"),
        mtp=True,
    )
    initial = model.HybridLM(config).cuda()
    batches = []
    for ends in (([0, 63, 191], [127, 254]), ([31, 32], [0, 1, 192])):
        tokens = torch.randint(3, 512, (2, 256), device="cuda")
        for row, offsets in enumerate(ends):
            tokens[row, offsets] = EOS
        labels = tokens.roll(-1, 1)
        labels[:, -8:] = -100
        batches.append((tokens, labels))
    reference = []
    result = []
    previous = model.DocumentMask.share_kda_metadata
    try:
        for shared in (False, True):
            torch._dynamo.reset()
            model.DocumentMask.share_kda_metadata = shared
            lm = copy.deepcopy(initial)
            compiled = torch.compile(lm)
            for index, (tokens, labels) in enumerate(batches):
                from model_hybrid.documents import mtp_labels

                lm.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses = compiled(tokens, labels, mtp_labels(tokens, labels, EOS))
                    loss = losses["loss"] + losses["mtp_loss"]
                loss.backward()
                values = [loss.detach(), *[p.grad.detach().clone() for p in lm.parameters()]]
                assert all(torch.isfinite(x).all() for x in values)
                if not shared:
                    reference.append(values)
                else:
                    for actual, expected in zip(values, reference[index], strict=True):
                        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)
                    result.append(
                        {
                            "layout": index,
                            "loss": loss.item(),
                            "max_absolute_difference": max(
                                max_error(a, b)
                                for a, b in zip(values, reference[index], strict=True)
                            ),
                        }
                    )
    finally:
        model.DocumentMask.share_kda_metadata = previous
    return {"gpu": torch.cuda.get_device_name(), "comparisons": result}


def checks(only=""):
    if only == "metadata":
        return shared_metadata_check()
    if only == "scalar_delta":
        import runpy
        from pathlib import Path

        return runpy.run_path(str(Path(__file__).with_name("check_gated_delta_cuda.py")))[
            "checks"
        ]()
    if only in ("consolidation", "consolidation_model", "consolidation_joint"):
        import runpy
        from pathlib import Path

        return runpy.run_path(str(Path(__file__).with_name("check_consolidation_cuda.py")))[
            "checks"
        ]({"consolidation_model": "model", "consolidation_joint": "joint-production"}.get(only, ""))
    if only == "graphed_muon":
        from trainer.optimizers import GraphedOrthogonalize, orthogonalize

        graphed = GraphedOrthogonalize()
        results = []
        for shape in (
            (1536, 1536),
            (4096, 1536),
            (128, 1536),
            (1536, 128),
            (1536, 4096),
            (512, 1536),
            (1536, 3072),
        ):
            torch.manual_seed(sum(shape))
            for iteration in range(3):
                value = torch.randn(shape, device="cuda")
                expected = orthogonalize(value)
                actual = graphed(value)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            results.append({"shape": shape, "replays": 3, "bitwise_equal": True})
        return {"graphed_muon": results}
    if only == "kda_intra_backend":
        from model_hybrid import kda_bench, kda_intra

        ranges = []

        def counted(*args, **kwargs):
            gates = kwargs["g"] if "g" in kwargs else args[2]
            offsets = kwargs["cu_seqlens"].tolist()
            start = next(a for a, b in pairwise(offsets) if b - a >= 16)
            block = gates[0, start : start + 16].reshape(16, -1, 32)
            spans = (block.amax(0) - block.amin(0)).amax(-1)
            ranges.append(
                {"fast_tiles": int((spans <= 32).sum()), "scalar_tiles": int((spans > 32).sum())}
            )
            return kda_intra.backward(*args, **kwargs)

        kda_intra.H100Intra.chunk_kda_bwd_intra = staticmethod(counted)
        kda_intra.install()
        cases = {
            str(shift): kda_bench.accuracy(
                kda.kda_kernel,
                torch.bfloat16,
                length=65,
                width=128,
                tolerance=2e-2,
                gate_bias_shift=shift,
            )
            for shift in (0, 4)
        }
        assert len(ranges) == 2, ranges
        assert sum(x["fast_tiles"] for x in ranges) > 0, ranges
        assert sum(x["scalar_tiles"] for x in ranges) > 0, ranges
        return {"gpu": torch.cuda.get_device_name(), "cases": cases, "guard_ranges": ranges}
    if only == "kda_intra_accuracy":
        import importlib
        from unittest.mock import patch

        from model_hybrid import kda_bench
        from model_hybrid.kernels.kda_intra import intra_backward

        module = importlib.import_module("fla.ops.kda.chunk_intra")
        calls = []

        class Candidate:
            def __getitem__(self, grid):
                def launch(**kwargs):
                    calls.append(1)
                    return intra_backward[grid](
                        **kwargs,
                        IS_VARLEN=kwargs["cu_seqlens"] is not None,
                        num_warps=2,
                        num_stages=1,
                    )

                return launch

        results = {}
        with patch.object(module, "chunk_kda_bwd_kernel_intra", Candidate()):
            for dtype, length, shift in (
                (torch.float32, 193, 0),
                (torch.bfloat16, 17, 0),
                (torch.bfloat16, 65, 0),
                (torch.bfloat16, 193, 0),
                (torch.bfloat16, 257, 0),
                (torch.bfloat16, 65, 4),
                (torch.bfloat16, 193, 4),
            ):
                results[f"{dtype}-{length}-shift{shift}"] = kda_bench.accuracy(
                    kda.kda_kernel,
                    dtype,
                    length=length,
                    width=128,
                    tolerance=5e-3 if dtype == torch.float32 else 2e-2,
                    gate_bias_shift=shift,
                )
        assert len(calls) == 7, calls
        return {"gpu": torch.cuda.get_device_name(), "cases": results, "calls": len(calls)}
    if only == "kda_wy_accuracy":
        from model_hybrid import kda_bench, kda_wy

        result = {"gpu": torch.cuda.get_device_name(), "reference": {}}
        for dtype in (torch.bfloat16, torch.float32):
            result["reference"][str(dtype)] = kda_bench.accuracy(
                kda.kda_kernel,
                dtype,
                length=193,
                width=128,
            )
        calls = []
        original_backward = kda_wy.backward

        def counted(*args, **kwargs):
            calls.append(1)
            return original_backward(*args, **kwargs)

        kda_wy.H100WY.chunk_kda_bwd_wy_dqkg_fused = staticmethod(counted)
        kda_wy.install()
        result["candidate"] = {}
        for length in (127, 193, 257):
            for dtype in (torch.bfloat16, torch.float32):
                result["candidate"][f"{dtype}-{length}"] = kda_bench.accuracy(
                    kda.kda_kernel,
                    dtype,
                    length=length,
                    width=128,
                    tolerance=5e-3 if dtype == torch.float32 else 2e-2,
                )
        result["custom_backward_calls"] = len(calls)
        assert len(calls) == 6, f"Expected six custom backward calls, got {len(calls)}"
        return result
    if only in ("kda_wy_tiling", "kda_wy_kernel", "kda_intra_kernel"):
        from model_hybrid.kda_bench import backward_tiling

        return backward_tiling(hoisted=only == "kda_wy_kernel", intra=only == "kda_intra_kernel")
    if only == "kda_saved":
        from functools import partial

        import fla.ops.kda

        original = fla.ops.kda.chunk_kda
        try:
            fla.ops.kda.chunk_kda = partial(original, disable_recompute=True)
            return {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "kda_saved_fp32": kda_against_reference(torch.float32, 1e-2),
                "kda_saved_bf16": kda_against_reference(torch.bfloat16, 5e-2),
            }
        finally:
            fla.ops.kda.chunk_kda = original
    if only == "loss":
        return {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "output_gradient": output_gradient_against_reference(),
            "fused_loss_vs_autograd": fused_loss_against_autograd(),
        }
    if only == "decode":
        return {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "decode_vs_forward": decode_against_forward(),
            "decode_timing": decode_timing(),
        }
    if only == "hnet":
        return {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "hnet_vs_fp64": hnet_against_reference(),
        }
    cases = (
        (torch.float32, 2, 12, 4, 300, 128, [[63, 64, 200], [150]]),
        (torch.bfloat16, 2, 12, 4, 300, 128, [[63, 64, 200], [150]]),
        (torch.bfloat16, 1, 4, 4, 129, 64, [[0, 70]]),
        (torch.bfloat16, 1, 8, 2, 1024, 128, [[]]),
    )
    return {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "flex_vs_fp64": [{"dtype": str(case[0]), **against_reference(*case)} for case in cases],
        # fla's Triton dots use TF32 even for fp32 inputs.
        "kda_vs_reference_fp32": kda_against_reference(torch.float32, 1e-2),
        "kda_vs_reference_bf16": kda_against_reference(torch.bfloat16, 5e-2),
        "softmax_gradient_vs_fp64": softmax_gradient_against_reference(),
        "fused_loss_vs_autograd": fused_loss_against_autograd(),
        "compiled_model": compiled_model(),
        "hnet_vs_fp64": hnet_against_reference(),
        "decode_vs_forward": decode_against_forward(),
        "decode_timing": decode_timing(),
        "compile_boundary": compile_boundary_timing(),
        "timing": [timing(documents=1), timing(documents=4)],
    }
