"""Gate correctness bắt buộc cho kernel fusion ở short_conv_fused.py (plan §10/§11).

So sánh output CHÍNH XÁC giữa:
  - bản GỐC 3 kernel: Bx=(B*x).contiguous(); y = C * causal_conv1d_update(Bx, state, ...)
    (dùng thẳng `causal_conv1d_update` THẬT của vllm cài trong môi trường -- không phải
    bản chép lại, để oracle đáng tin)
  - bản FUSED 1 kernel: causal_conv1d_gated_update(B, C, x, state, ...)
cho cả OUTPUT lẫn CONV_STATE sau khi chạy (state sai sẽ làm hỏng các decode step sau,
không chỉ step hiện tại -- đây là lỗi âm thầm nguy hiểm nhất nếu bỏ qua).

CHỈ CHẠY ĐƯỢC TRÊN MÁY CÓ GPU NVIDIA + torch + triton + vllm (v0.22.1) cài sẵn.
Không chạy được trong môi trường viết code (không có CUDA) -- đây là lý do kernel này
CHƯA được coi là đã verify, dù logic đã đối chiếu kỹ với source thật (xem plan §11).

Cách chạy trên máy GPU thật:
    pip install torch triton  # nếu chưa có, thường đã có sẵn trong image vllm-openai
    PYTHONPATH=. python3 test_fused_short_conv.py
Thoát code 0 + in "ALL PASS" nghĩa là qua gate. BẤT KỲ FAIL nào -- KHÔNG được dùng
kernel này để nộp bài, quay lại sửa hoặc bỏ (an toàn hơn nộp một kernel sai).
"""

from __future__ import annotations

import sys

import torch

from short_conv_fused import causal_conv1d_gated_update

try:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
except ImportError as e:
    print(f"CẦN cài vllm v0.22.1 thật để lấy oracle causal_conv1d_update: {e!r}")
    sys.exit(1)


def make_case(batch: int, dim: int, width: int, num_cache_lines: int, dtype, device, seed: int):
    g = torch.Generator(device=device).manual_seed(seed)
    B = torch.randn(batch, dim, generator=g, dtype=dtype, device=device)
    C = torch.randn(batch, dim, generator=g, dtype=dtype, device=device)
    x = torch.randn(batch, dim, generator=g, dtype=dtype, device=device)
    weight = torch.randn(dim, width, generator=g, dtype=dtype, device=device) * 0.1
    bias = torch.randn(dim, generator=g, dtype=dtype, device=device) * 0.1
    state_len = width - 1
    conv_state = torch.randn(
        num_cache_lines, dim, state_len, generator=g, dtype=dtype, device=device
    )
    # hoán vị để bắt lỗi indexing (không giả định conv_state_indices == arange(batch))
    perm = torch.randperm(num_cache_lines, generator=g, device=device)[:batch]
    conv_state_indices = perm.to(torch.int32)
    return B, C, x, weight, bias, conv_state, conv_state_indices


def run_case(batch, dim, width, num_cache_lines, dtype, device, seed) -> bool:
    B, C, x, weight, bias, conv_state, conv_state_indices = make_case(
        batch, dim, width, num_cache_lines, dtype, device, seed
    )

    state_ref = conv_state.clone()
    state_fused = conv_state.clone()

    Bx_ref = (B * x).contiguous()
    y_ref = causal_conv1d_update(
        Bx_ref,
        state_ref,
        weight,
        bias,
        activation=None,
        conv_state_indices=conv_state_indices,
    )
    y_ref = C * y_ref

    y_fused = causal_conv1d_gated_update(
        B, C, x, state_fused, weight, bias, conv_state_indices=conv_state_indices
    )

    out_ok = torch.allclose(y_ref, y_fused, atol=1e-2, rtol=1e-2)
    state_ok = torch.allclose(state_ref, state_fused, atol=1e-2, rtol=1e-2)

    tag = f"batch={batch} dim={dim} width={width} cache_lines={num_cache_lines} dtype={dtype} seed={seed}"
    if out_ok and state_ok:
        print(f"[PASS] {tag}")
        return True
    print(f"[FAIL] {tag} out_ok={out_ok} state_ok={state_ok}")
    if not out_ok:
        diff = (y_ref - y_fused).abs()
        print(f"       max|diff out|={diff.max().item():.6g} mean|diff|={diff.mean().item():.6g}")
    if not state_ok:
        diff = (state_ref - state_fused).abs()
        print(f"       max|diff state|={diff.max().item():.6g}")
    return False


def main() -> None:
    if not torch.cuda.is_available():
        print("CẦN GPU CUDA để chạy test này (Triton kernel không chạy được trên CPU).")
        sys.exit(1)

    device = "cuda"
    dim = 2048  # LFM2.5-1.2B conv_dim theo plan
    width = 3  # LFM2 L_cache=3
    all_pass = True
    for dtype in (torch.bfloat16,):  # ShortConv layer giữ BF16, không quantize (plan §1)
        for batch in (1, 2, 4, 8, 16):
            for num_cache_lines in (batch, batch + 8):  # cả trường hợp cache > batch (chọn lọc)
                for seed in (0, 1, 2):
                    ok = run_case(batch, dim, width, num_cache_lines, dtype, device, seed)
                    all_pass = all_pass and ok

    if all_pass:
        print("ALL PASS")
        sys.exit(0)
    else:
        print("CO FAIL -- KHONG duoc dung kernel nay de nop bai.")
        sys.exit(1)


if __name__ == "__main__":
    main()
