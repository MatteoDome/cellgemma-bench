"""Shared Stage 1 HF inference, checkpointing, and CLI helpers for CellGemma."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from cellgemma_bench.prompting import wrap_gemma4_turn

MISSING_SENTINELS: Final[frozenset[str]] = frozenset(
    {"", "NA", "N/A", "NAN", "NULL", "NONE"}
)


def split_csv_arg(raw: str | None) -> list[str] | None:
    """Parse a non-empty comma-separated CLI filter string."""
    if raw is None:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    if not items:
        raise ValueError(
            f"Filter argument must contain at least one non-empty value, got {raw!r}"
        )
    return items


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats into strict RFC-8259 JSON values."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return sanitize_json_value(obj.tolist())
    return obj


def load_predictions_jsonl(
    path: Path,
    key_fields: Sequence[str],
    expected_signature: Mapping[str, Any] | None = None,
    require_signature: bool = False,
) -> dict[tuple[str, ...], str]:
    """Load precomputed or checkpointed Stage 1 residual texts keyed by tuple of fields."""
    preds: dict[tuple[str, ...], str] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed JSON in {path} at line {line_no}: {exc.msg}"
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(
                f"Expected JSON object in {path} at line {line_no}, got {type(row).__name__}"
            )
        if expected_signature is not None:
            if "run_signature" not in row:
                if require_signature:
                    raise ValueError(
                        f"Checkpoint {path} line {line_no} missing required 'run_signature'."
                    )
            elif row["run_signature"] != expected_signature:
                raise ValueError(
                    f"Checkpoint {path} line {line_no} has run_signature={row['run_signature']} "
                    f"which does not match current run {expected_signature}; "
                    "use a new --output-dir."
                )
        missing = [f for f in (*key_fields, "residual_text") if f not in row]
        if missing:
            raise KeyError(
                f"Checkpoint {path} line {line_no} missing required fields: {missing}"
            )
        residual_raw = row["residual_text"]
        if not isinstance(residual_raw, str):
            raise ValueError(
                f"Checkpoint {path} line {line_no} 'residual_text' must be a string, "
                f"got {type(residual_raw).__name__}"
            )
        key = tuple(str(row[f]) for f in key_fields)
        if key in preds:
            raise ValueError(f"Duplicate checkpoint key {key} in {path} at line {line_no}")
        preds[key] = residual_raw
    return preds


def generate_and_checkpoint_residuals(
    checkpoint_path: Path,
    pending_prompts: Sequence[tuple[tuple[str, ...], str]],
    key_fields: Sequence[str],
    run_signature: Mapping[str, Any],
    model_id: str,
    load_in_4bit: bool,
    dtype_name: str,
    max_new_tokens: int,
    temperature: float = 0.7,
    seed: int | None = None,
) -> dict[tuple[str, ...], str]:
    """Run Stage 1 inference while incrementally appending each prediction to JSONL."""
    if not pending_prompts:
        return {}
    needs_newline = False
    if checkpoint_path.exists() and checkpoint_path.stat().st_size > 0:
        needs_newline = not checkpoint_path.read_bytes().endswith(b"\n")
    with checkpoint_path.open("a", encoding="utf-8") as ckpt_f:
        if needs_newline:
            ckpt_f.write("\n")

        def _append_ckpt(item_key: tuple[str, ...], residual_text: str) -> None:
            rec: dict[str, Any] = {
                field: val for field, val in zip(key_fields, item_key, strict=True)
            }
            rec["residual_text"] = residual_text
            rec["run_signature"] = dict(run_signature)
            ckpt_f.write(json.dumps(sanitize_json_value(rec), allow_nan=False) + "\n")
            ckpt_f.flush()

        return generate_stage1_residuals(
            pending_prompts,
            model_id=model_id,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            load_in_4bit=load_in_4bit,
            dtype_name=dtype_name,
            seed=seed,
            on_item=_append_ckpt,
        )


def resolve_torch_dtype(dtype_name: str) -> Any:
    """Resolve torch compute dtype, avoiding float16 overflow on pre-Ampere GPUs (e.g. T4)."""
    import torch

    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    if dtype_name != "auto":
        raise ValueError(
            f"Unsupported dtype '{dtype_name}'; use auto, float16, bfloat16, or float32."
        )
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float32
    return torch.bfloat16


def build_stage1_device_map(
    has_per_layer_embeddings: bool,
    load_in_4bit: bool,
    compute_dtype: Any,
    gpu_count: int,
    num_hidden_layers: int | None = None,
) -> tuple[str | dict[str, int | str], bool]:
    """Place Gemma4 Per-Layer Embeddings off GPU 0 for T4 4-bit and unquantized FP32 runs."""
    import torch

    if (
        load_in_4bit
        and compute_dtype == torch.float32
        and has_per_layer_embeddings
        and gpu_count >= 1
    ):
        ple_device: int | str = 1 if gpu_count >= 2 else "cpu"
        cpu_offload = ple_device == "cpu"
        device_map: dict[str, int | str] = {
            "model.embed_tokens": 0,
            "model.embed_tokens_per_layer": ple_device,
            "model.per_layer_model_projection": 0,
            "model.per_layer_projection_norm": 0,
            "model.rotary_emb": 0,
            "model.layers": 0,
            "model.norm": 0,
            "lm_head": 0,
        }
        return device_map, cpu_offload
    if (
        not load_in_4bit
        and compute_dtype == torch.float32
        and has_per_layer_embeddings
        and gpu_count >= 2
    ):
        n_layers = (
            int(num_hidden_layers)
            if (num_hidden_layers is not None and int(num_hidden_layers) > 1)
            else 42
        )
        split_idx = max(1, (n_layers * 45) // 100)
        device_map_fp32: dict[str, int | str] = {
            "model.embed_tokens": 0,
            "model.embed_tokens_per_layer": "cpu",
            "model.per_layer_model_projection": 0,
            "model.per_layer_projection_norm": 0,
            "model.rotary_emb": 0,
            "model.norm": 1,
            "lm_head": 0,
        }
        for layer_idx in range(n_layers):
            device_map_fp32[f"model.layers.{layer_idx}"] = 0 if layer_idx < split_idx else 1
        return device_map_fp32, True
    return "auto", False


def _retarget_cpu_offload_hooks(hook: Any, cpu_device: Any) -> bool:
    """Retarget accelerate CPU-offload hooks so lookup runs on CPU instead of staging to GPU."""
    retargeted = False
    if getattr(hook, "offload", False) and hasattr(hook, "execution_device"):
        hook.execution_device = cpu_device
        retargeted = True
    for child in getattr(hook, "hooks", ()) or ():
        if _retarget_cpu_offload_hooks(child, cpu_device):
            retargeted = True
    return retargeted


def attach_ple_device_hook(model: Any) -> bool:
    """Execute offloaded embed_tokens_per_layer on CPU and move outputs to embed_tokens' device."""
    import torch

    base = getattr(model, "model", None)
    ple = getattr(base, "embed_tokens_per_layer", None)
    emb = getattr(base, "embed_tokens", None)
    if ple is None or emb is None or not hasattr(ple, "weight") or not hasattr(emb, "weight"):
        return False
    target_device = emb.weight.device
    cpu_device = torch.device("cpu")
    hf_hook = getattr(ple, "_hf_hook", None)
    retargeted = (
        _retarget_cpu_offload_hooks(hf_hook, cpu_device)
        if hf_hook is not None
        else False
    )
    if retargeted:
        for mod in ple.modules():
            for buf_name, buf in list(mod._buffers.items()):
                if buf is not None and buf.device.type != "meta":
                    mod._buffers[buf_name] = buf.to(cpu_device)
        base_buffers = getattr(base, "_buffers", None)
        if isinstance(base_buffers, dict):
            for buf_name, buf in list(base_buffers.items()):
                if buf is not None and buf.device.type != "meta" and buf.device != target_device:
                    base_buffers[buf_name] = buf.to(target_device)
    if not retargeted and ple.weight.device == target_device:
        return False
    if hf_hook is None and ple.weight.device != target_device and ple.weight.device.type != "meta":
        ple_device = ple.weight.device

        def _move_inputs_to_ple_device(
            _module: Any, inputs: tuple[Any, ...]
        ) -> tuple[Any, ...]:
            return tuple(
                arg.to(ple_device) if hasattr(arg, "to") else arg for arg in inputs
            )

        ple.register_forward_pre_hook(_move_inputs_to_ple_device)

    def _move_to_embed_device(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        return output.to(target_device)

    ple.register_forward_hook(_move_to_embed_device)
    return True


def generate_stage1_residuals[KeyT: tuple[str, ...]](
    prompts_with_keys: Sequence[tuple[KeyT, str]],
    model_id: str,
    temperature: float,
    max_new_tokens: int,
    load_in_4bit: bool = False,
    dtype_name: str = "auto",
    seed: int | None = None,
    on_item: Callable[[KeyT, str], None] | None = None,
) -> dict[KeyT, str]:
    """Run CellGemma Stage 1 generation on a GPU host using transformers."""
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and non-negative, got {temperature}")
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
    if not prompts_with_keys:
        return {}

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    compute_dtype = resolve_torch_dtype(dtype_name)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    config = AutoConfig.from_pretrained(model_id)
    text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
    has_ple = bool(
        getattr(config, "hidden_size_per_layer_input", 0)
        or getattr(text_cfg, "hidden_size_per_layer_input", 0)
    )
    num_layers_raw = getattr(text_cfg, "num_hidden_layers", None)
    num_layers = int(num_layers_raw) if isinstance(num_layers_raw, int) else None
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    device_map, cpu_offload = build_stage1_device_map(
        has_ple, load_in_4bit, compute_dtype, gpu_count, num_hidden_layers=num_layers
    )

    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
            llm_int8_enable_fp32_cpu_offload=cpu_offload,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            dtype=compute_dtype,
            device_map=device_map,
        ).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map=device_map,
            dtype=compute_dtype,
        ).eval()

    ple_hooked = attach_ple_device_hook(model)
    ple_mod = getattr(getattr(model, "model", None), "embed_tokens_per_layer", None)
    ple_hook = getattr(ple_mod, "_hf_hook", None)
    ple_exec_device = getattr(ple_hook, "execution_device", None)
    emb_mod = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    input_device = (
        emb_mod.weight.device
        if emb_mod is not None and hasattr(emb_mod, "weight")
        else model.device
    )

    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = [
        tid
        for tid in (tokenizer.eos_token_id, eot_id)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id
    ]
    total_prompts = len(prompts_with_keys)
    vram_str = (
        " ".join(f"gpu{i}={torch.cuda.memory_allocated(i) / 1e9:.2f}GB" for i in range(gpu_count))
        if gpu_count
        else "cpu"
    )
    print(
        f"Stage 1 HF config: model={model_id} load_in_4bit={load_in_4bit} "
        f"compute_dtype={compute_dtype} ple_hooked={ple_hooked} "
        f"ple_exec_device={ple_exec_device} "
        f"vram=[{vram_str}] eos_ids={eos_ids} prompts={total_prompts}",
        flush=True,
    )

    results: dict[KeyT, str] = {}
    for idx, (key, prompt) in enumerate(prompts_with_keys, start=1):
        t0 = time.perf_counter()
        wrapped = wrap_gemma4_turn(prompt)
        inputs = tokenizer(
            wrapped, return_tensors="pt", add_special_tokens=False
        ).to(input_device)
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": eos_ids if eos_ids else None,
        }
        if temperature == 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
        gen_tokens = int(outputs.shape[1] - inputs["input_ids"].shape[1])
        decoded = tokenizer.decode(
            outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        elapsed = time.perf_counter() - t0
        preview = " ".join(decoded.split())[:80]
        label = "/".join(key)
        print(
            f"[{idx}/{total_prompts}] {label}: "
            f"{gen_tokens} tokens in {elapsed:.1f}s (preview: {preview})",
            flush=True,
        )
        results[key] = decoded
        if on_item is not None:
            on_item(key, decoded)
    return results
