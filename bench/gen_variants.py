#!/usr/bin/env python3
"""Sinh các docker-compose biến thể cho Bước 2 (fusion, E1/E2/E2b) và Bước 3 (chunk, E3/E4)
của plan_v2_58_to_80.md, để A/B trên harness (replay_trace.py) mà không phải tay sửa YAML
mỗi lần. Baseline "an toàn" (Bước 1) là ../docker-compose.v2.yml — không sinh lại ở đây.

CHƯA CHẠY THỬ trên GPU thật (máy dev không có MIG H200) — trước khi dùng để A/B thật,
phải qua gate ở plan §4 Bước 1 (boot local OK, replay x3, 100% HTTP 200) cho TỪNG biến thể.

Dùng:
    python3 gen_variants.py            # ghi ra ../variants/docker-compose.<name>.yml
"""
from __future__ import annotations

import json
from pathlib import Path

BASE_COMMAND = [
    "--model=/model",
    "--served-model-name=LFM2.5-1.2B-Instruct",
    "--host=0.0.0.0",
    "--port=8000",
    "--max-model-len=16384",
    "--gpu-memory-utilization=0.95",
    "--tensor-parallel-size=1",
    "--max-num-seqs=16",
    "--enable-chunked-prefill",
    "--enable-prefix-caching",
    "--mamba-cache-mode=align",
    "--quantization=fp8",
]

# plan §4 Bước 2
E1_CFG = {"custom_ops": ["+rms_norm", "+quant_fp8"]}
E2_CFG = {**E1_CFG, "pass_config": {"enable_qk_norm_rope_fusion": True}}
E2B_CFG = {**E2_CFG, "cudagraph_capture_sizes": list(range(1, 17))}


def compilation_config_flag(cfg: dict) -> str:
    return "--compilation-config=" + json.dumps(cfg, separators=(",", ":"))


# name -> (chunk_tokens, extra_flags, note)
VARIANTS: dict[str, tuple[int, list[str], str]] = {
    # Bước 2 — fusion (plan §4 Bước 2, E1/E2/E2b). KHÔNG dùng +silu_and_mul (§6 không-làm).
    "e1_fuse_norm_quant": (4096, [compilation_config_flag(E1_CFG)],
                            "ép kernel CUDA fused rms_norm_dynamic_per_token_quant"),
    "e2_fuse_qknorm_rope": (4096, [compilation_config_flag(E2_CFG)],
                             "E1 + qk_norm_rope fusion cho 6 attention layer"),
    "e2b_cudagraph_dense": (4096, [compilation_config_flag(E2B_CFG)],
                             "E2 + cudagraph_capture_sizes dày 1-16 (concurrency thực 5-9)"),
    # Bước 3 — chunk sweep (plan §4 Bước 3, E3). 992 = giá trị vàng (§8.2 mục 3, §9.2).
    "e3_chunk_2048": (2048, [], "chunk sweep — kiểm tra head-of-line blocking"),
    "e3_chunk_1024": (1024, [], "chunk sweep — boundary KHÔNG rơi vào shared prefix"),
    "e3_chunk_992": (992, [], "GIÁ TRỊ VÀNG: boundary đầu nằm trong S=1000 -> turn-1 conv2+ hit ~992/2150 tok"),
    "e3_chunk_512": (512, [], "chunk sweep — HOL blocking thấp nhất, overhead step cao nhất"),
    # Bước 3 — E4 tuỳ chọn (plan §4 Bước 3, E4). Gate: GPQA subset delta < 5đ trước khi giữ.
    "e4_kv_fp8": (4096, ["--kv-cache-dtype=fp8_e4m3"],
                  "KV fp8_e4m3 — lợi ích nhỏ theo ước tính (~0.1-0.25ms TPOT), rủi ro accuracy do "
                  "calculate_kv_scales bị force-disable cho hybrid (scale=1.0)"),
}

YAML_TEMPLATE = """# AUTO-GENERATED bởi gen_variants.py — biến thể: {name}
# {note}
# CHƯA CHẠY THỬ trên GPU thật — phải qua gate plan §4 Bước 1 trước khi dùng để A/B/nộp bài.
services:
  model:
    image: vllm/vllm-openai:v0.22.1
    entrypoint:
      - python3
      - -m
      - vllm.entrypoints.openai.api_server
    command:
{command_lines}
    environment:
      - VLLM_LOGGING_LEVEL=WARNING
      - VLLM_NO_USAGE_STATS=1
      - VLLM_DO_NOT_TRACK=1
      - HF_HUB_OFFLINE=1
    ports: ["8000:8000"]
    shm_size: "2g"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
"""


def yaml_flag_line(flag: str) -> str:
    if "{" in flag or "}" in flag:
        escaped = flag.replace("'", "''")
        return f"      - '{escaped}'"
    return f"      - {flag}"


def render(name: str, chunk: int, extra: list[str], note: str) -> str:
    flags = BASE_COMMAND + [f"--max-num-batched-tokens={chunk}"] + extra
    command_lines = "\n".join(yaml_flag_line(f) for f in flags)
    return YAML_TEMPLATE.format(name=name, note=note, command_lines=command_lines)


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "variants"
    out_dir.mkdir(exist_ok=True)
    for name, (chunk, extra, note) in VARIANTS.items():
        content = render(name, chunk, extra, note)
        path = out_dir / f"docker-compose.{name}.yml"
        path.write_text(content)
        print(f"wrote {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")


if __name__ == "__main__":
    main()
