"""Kernel Triton fusion hẹp cho ShortConv.forward_cuda nhánh DECODE (plan_v2 §10/§11).

Thay 3 kernel launch:
    Bx_d = (B_d * x_d).contiguous()      # elementwise + copy
    Bx    = causal_conv1d_update(Bx_d, conv_state, weight, bias, activation=None,
                                  conv_state_indices=state_indices_tensor_d)
    y     = C_d * Bx                      # elementwise
bằng 1 kernel duy nhất `causal_conv1d_gated_update(B_d, C_d, x_d, ...)`.

QUAN TRỌNG — phạm vi cố ý thu hẹp, KHÔNG phải kernel tổng quát:
Chỉ đúng cho call-site decode thật của LFM2 ShortConv trong vLLM v0.22.1
(`vllm/model_executor/layers/mamba/short_conv.py:192-203`), tức:
  - input 2D (batch, dim) — 1 token/sequence (đã unsqueeze thành seqlen=1)
  - query_start_loc=None (không varlen)
  - không truyền block_idx_last_scheduled_token/initial_state_idx
    -> IS_APC_ENABLED=False tại call site thật (đã xác nhận đọc source, xem §10.1/§11
       trong plan — sửa lại nhận định trước đó là APC pointer-indirection ĐANG được
       LFM2 dùng; thực ra align-mode compat của LFM2 nằm ở chỗ khác: state_indices_tensor_d
       do scheduler tính, không phải cờ APC trong kernel này)
  - không spec decode (num_accepted_tokens=None) — LFM2 + align mode cấm spec decode
    theo chính plan (PR #30877), nên nhánh IS_SPEC_DECODING không cần giữ
  - activation=None (LFM2 không dùng SILU trong ShortConv, xem short_conv.py:181/199)

Kernel dưới đây được viết bằng cách COPY gần như nguyên văn phần tính conv
(`_causal_conv1d_update_kernel`, causal_conv1d.py:751-1068 của vLLM v0.22.1) và chỉ
sửa 3 điểm (đánh dấu "FUSION POINT" trong comment):
  1. load x -> load B, load x, nhân tại chỗ (thay vì nhận Bx đã nhân sẵn)
  2. tương tự cho token hiện tại trong vòng lặp accumulate
  3. nhân kết quả conv với C trước khi store (thay vì nhân C ở ngoài kernel)
Toàn bộ state-cache addressing, mask, rolling window logic GIỮ NGUYÊN cấu trúc gốc.

CHƯA CHẠY THỬ TRÊN GPU THẬT (môi trường viết code không có CUDA). Phải qua gate
correctness (`test_fused_short_conv.py` trong cùng thư mục) trên máy có GPU trước
khi dùng cho bất kỳ bản nộp nào — xem plan §11.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
except ImportError:  # môi trường dev không có vllm cài — cho phép import module để đọc/lint
    NULL_BLOCK_ID = -1


@triton.jit()
def _short_conv_gated_update_kernel(
    b_ptr,  # (batch, dim, 1) - gate B
    c_ptr,  # (batch, dim, 1) - gate C
    x_ptr,  # (batch, dim, 1) - x thô (CHƯA nhân B)
    w_ptr,  # (dim, width)
    bias_ptr,
    conv_state_ptr,
    conv_state_indices_ptr,
    o_ptr,  # (batch, dim, 1)
    batch: int,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    state_len: tl.constexpr,
    num_cache_lines: tl.constexpr,
    stride_b_seq: tl.constexpr,
    stride_b_dim: tl.constexpr,
    stride_b_token: tl.int64,
    stride_c_seq: tl.constexpr,
    stride_c_dim: tl.constexpr,
    stride_c_token: tl.int64,
    stride_x_seq: tl.constexpr,
    stride_x_dim: tl.constexpr,
    stride_x_token: tl.int64,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_conv_state_seq: tl.constexpr,
    stride_conv_state_dim: tl.constexpr,
    stride_conv_state_tok: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.int64,
    null_block_id: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    HAS_NULL_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    idx_seq = tl.program_id(0)
    if idx_seq >= batch:
        return

    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)

    # conv_state_init=0, current_last_index=0: IS_APC_ENABLED=False luôn cho call-site này
    conv_states_input_coord = tl.load(
        conv_state_indices_ptr + idx_seq * stride_state_indices
    ).to(tl.int64)

    if HAS_NULL_BLOCK:
        if conv_states_input_coord == null_block_id:
            return

    # not IS_VARLEN: single-token decode, batch-indexed
    query_start_index = idx_seq * seqlen
    x_offset = idx_seq * stride_x_seq
    b_offset = idx_seq * stride_b_seq
    c_offset = idx_seq * stride_c_seq
    o_offset = idx_seq * stride_o_seq

    # STEP 1: đọc state lịch sử (KERNEL_WIDTH=3 cho LFM2 -> cần col0, col1)
    conv_states_base = (
        conv_state_ptr
        + (conv_states_input_coord * stride_conv_state_seq)
        + (idx_feats * stride_conv_state_dim)
    )
    mask_w = idx_feats < dim
    prior_tokens = conv_states_base
    if KERNEL_WIDTH >= 2:
        col0 = tl.load(prior_tokens, mask_w, 0.0)
    if KERNEL_WIDTH >= 3:
        col1 = tl.load(prior_tokens + 1 * stride_conv_state_tok, mask_w, 0.0)
    if KERNEL_WIDTH >= 4:
        col2 = tl.load(prior_tokens + 2 * stride_conv_state_tok, mask_w, 0.0)

    # STEP 2: load history window + FUSION POINT 1 (gate B*x tại chỗ thay vì nhận sẵn)
    idx_tokens = tl.arange(0, NP2_STATELEN)
    conv_state_ptrs_source = (
        conv_state_ptr
        + (conv_states_input_coord * stride_conv_state_seq)
        + (idx_feats * stride_conv_state_dim)[None, :]
        + ((idx_tokens + seqlen) * stride_conv_state_tok)[:, None]
    )
    mask = (
        (conv_states_input_coord < num_cache_lines)
        & ((idx_tokens + seqlen) < state_len)[:, None]
        & (idx_feats < dim)[None, :]
    )
    conv_state_hist = tl.load(conv_state_ptrs_source, mask, other=0.0)

    VAL = state_len - seqlen
    b_base = b_ptr + b_offset + (idx_feats * stride_b_dim)
    x_base = x_ptr + x_offset + (idx_feats * stride_x_dim)
    b_ptrs = b_base[None, :] + ((idx_tokens - VAL) * stride_b_token)[:, None]
    x_ptrs = x_base[None, :] + ((idx_tokens - VAL) * stride_x_token)[:, None]
    mask_x = (
        (idx_tokens - VAL >= 0)[:, None]
        & (idx_tokens - VAL < seqlen)[:, None]
        & (idx_feats < dim)[None, :]
    )
    loaded_b = tl.load(b_ptrs, mask_x, 0.0)
    loaded_x_raw = tl.load(x_ptrs, mask_x, 0.0)
    loaded_gated = loaded_b * loaded_x_raw  # FUSION POINT 1
    tl.debug_barrier()

    new_conv_state = tl.where(mask, conv_state_hist, loaded_gated)

    # write-back state (current_last_index=0 -> cùng coord với input)
    conv_state_ptrs_target = (
        conv_state_ptr
        + (conv_states_input_coord * stride_conv_state_seq)
        + (idx_feats * stride_conv_state_dim)
    )[None, :] + (idx_tokens * stride_conv_state_tok)[:, None]
    mask_store = (idx_tokens < state_len)[:, None] & (idx_feats < dim)[None, :]
    tl.store(conv_state_ptrs_target, new_conv_state, mask_store)

    # STEP 3: bias
    if HAS_BIAS:
        bias = bias_ptr + idx_feats
        acc_preload = tl.load(bias, mask=mask_w, other=0.0).to(tl.float32)
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)

    # STEP 4: preload trọng số conv (KERNEL_WIDTH<=4 đủ cho LFM2 K=3; mở rộng nếu cần K lớn hơn)
    w_base = w_ptr + (idx_feats * stride_w_dim)
    if KERNEL_WIDTH >= 2:
        w_col0 = tl.load(w_base + 0 * stride_w_width, mask_w, other=0.0)
        w_col1 = tl.load(w_base + 1 * stride_w_width, mask_w, other=0.0)
    if KERNEL_WIDTH >= 3:
        w_col2 = tl.load(w_base + 2 * stride_w_width, mask_w, other=0.0)
    if KERNEL_WIDTH >= 4:
        w_col3 = tl.load(w_base + 3 * stride_w_width, mask_w, other=0.0)

    mask_x_1d = idx_feats < dim

    # STEP 5: seqlen luôn =1 cho decode -> vòng lặp chạy đúng 1 lần
    for idx_token in tl.range(seqlen):
        acc = acc_preload
        matrix_w = w_col0
        matrix_x = col0
        for j in tl.static_range(KERNEL_WIDTH):
            if KERNEL_WIDTH == 3:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    # FUSION POINT 2: gate B*x cho token hiện tại
                    b_ptrs_1d = b_base + idx_token * stride_b_token
                    x_ptrs_1d = x_base + idx_token * stride_x_token
                    matrix_x = tl.load(b_ptrs_1d, mask=mask_x_1d) * tl.load(
                        x_ptrs_1d, mask=mask_x_1d
                    )
            elif KERNEL_WIDTH == 4:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    matrix_x = col2
                elif j == 3:
                    matrix_w = w_col3
                    b_ptrs_1d = b_base + idx_token * stride_b_token
                    x_ptrs_1d = x_base + idx_token * stride_x_token
                    matrix_x = tl.load(b_ptrs_1d, mask=mask_x_1d) * tl.load(
                        x_ptrs_1d, mask=mask_x_1d
                    )
            acc += matrix_x * matrix_w

        # FUSION POINT 3: nhân gate C trước khi store (thay vì `y = C_d * Bx` bên ngoài)
        c_ptrs_1d = c_ptr + c_offset + idx_token * stride_c_token + idx_feats * stride_c_dim
        loaded_c = tl.load(c_ptrs_1d, mask=mask_x_1d, other=0.0)
        acc = acc * loaded_c

        mask_1d = (idx_token < seqlen) & (idx_feats < dim)
        o_ptrs = o_ptr + o_offset + idx_token * stride_o_token + idx_feats * stride_o_dim
        tl.store(o_ptrs, acc, mask=mask_1d)


def causal_conv1d_gated_update(
    B: torch.Tensor,
    C: torch.Tensor,
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    conv_state_indices: torch.Tensor | None = None,
    null_block_id: int = NULL_BLOCK_ID,
) -> torch.Tensor:
    """Thay thế: Bx=(B*x).contiguous(); y = C * causal_conv1d_update(Bx, conv_state,
    weight, bias, activation=None, conv_state_indices=...). CHỈ cho decode 1-token/seq,
    2D input (batch, dim) -- đúng call-site thật ở short_conv.py:192-203. Xem docstring
    module này cho các ràng buộc phạm vi đầy đủ.
    """
    assert B.shape == C.shape == x.shape, "B, C, x phải cùng shape (batch, dim)"
    assert x.dim() == 2, (
        "chỉ hỗ trợ decode 1-token/seq (batch, dim) -- không dùng cho prefill/varlen"
    )

    original_dtype = x.dtype
    state_dtype = conv_state.dtype
    B = B.to(state_dtype)
    C = C.to(state_dtype)
    x = x.to(state_dtype)

    B3 = B.unsqueeze(-1)
    C3 = C.unsqueeze(-1)
    x3 = x.unsqueeze(-1)
    out = torch.empty_like(x3)

    batch, dim, seqlen = x3.shape
    _, width = weight.shape
    num_cache_lines, _, _ = conv_state.size()
    state_len = width - 1
    np2_statelen = triton.next_power_of_2(state_len)

    stride_b_seq, stride_b_dim, stride_b_token = B3.stride()
    stride_c_seq, stride_c_dim, stride_c_token = C3.stride()
    stride_x_seq, stride_x_dim, stride_x_token = x3.stride()
    stride_o_seq, stride_o_dim, stride_o_token = out.stride()
    stride_w_dim, stride_w_width = weight.stride()
    stride_istate_seq, stride_istate_dim, stride_istate_token = conv_state.stride()
    stride_state_indices = (
        conv_state_indices.stride(0) if conv_state_indices is not None else 0
    )

    def grid(META):
        return (batch, triton.cdiv(dim, META["BLOCK_N"]))

    _short_conv_gated_update_kernel[grid](
        B3,
        C3,
        x3,
        weight,
        bias,
        conv_state,
        conv_state_indices,
        out,
        batch,
        dim,
        seqlen,
        state_len,
        num_cache_lines,
        stride_b_seq,
        stride_b_dim,
        stride_b_token,
        stride_c_seq,
        stride_c_dim,
        stride_c_token,
        stride_x_seq,
        stride_x_dim,
        stride_x_token,
        stride_w_dim,
        stride_w_width,
        stride_istate_seq,
        stride_istate_dim,
        stride_istate_token,
        stride_state_indices,
        stride_o_seq,
        stride_o_dim,
        stride_o_token,
        null_block_id,
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=width,
        NP2_STATELEN=np2_statelen,
        HAS_NULL_BLOCK=null_block_id is not None,
        BLOCK_N=256,
    )
    return out.squeeze(-1).to(original_dtype)
