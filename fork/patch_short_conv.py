"""Monkeypatch ShortConv.forward_cuda để dùng kernel fusion hẹp ở nhánh decode
(plan_v2 §10/§11). KHÔNG đổi entrypoint/command của container (yêu cầu bắt buộc của
đề bài) -- module này được nạp tự động lúc Python khởi động qua `sitecustomize.py`
(xem file cùng thư mục), trỏ tới bằng biến môi trường PYTHONPATH trong compose.

Nhánh prefill giữ NGUYÊN VĂN so với gốc (`causal_conv1d_fn`, không đụng tới) --
chỉ nhánh decode (has_decode) đổi 3 kernel (B*x, causal_conv1d_update, C*y)
thành 1 kernel `causal_conv1d_gated_update`.

Nguồn gốc: vllm/model_executor/layers/mamba/short_conv.py:106-209, tag v0.22.1
(tải trực tiếp từ GitHub, xem plan §10 để đối chiếu).
"""

from __future__ import annotations

import torch

from vllm.model_executor.layers.mamba import short_conv as _sc_mod
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionMetadata

from short_conv_fused import causal_conv1d_gated_update

_ORIGINAL_FORWARD_CUDA = _sc_mod.ShortConv.forward_cuda
_PATCH_APPLIED_FLAG = "_ai_race_fused_short_conv_patch_applied"


def _forward_cuda_fused(self, hidden_states: torch.Tensor, output: torch.Tensor):
    forward_context = _sc_mod.get_forward_context()
    attn_metadata_raw = forward_context.attn_metadata
    attn_metadata = None
    if attn_metadata_raw is not None:
        assert isinstance(attn_metadata_raw, dict)
        attn_metadata = attn_metadata_raw[self.prefix]
        assert isinstance(attn_metadata, ShortConvAttentionMetadata)
        conv_state = (
            self.kv_cache[0]
            if _sc_mod.is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        state_indices_tensor_p = attn_metadata.state_indices_tensor_p
        state_indices_tensor_d = attn_metadata.state_indices_tensor_d
        has_initial_states_p = attn_metadata.has_initial_states_p
        query_start_loc_p = attn_metadata.query_start_loc_p

    BCx, _ = self.in_proj(hidden_states)
    B, C, x = BCx.chunk(3, dim=-1)

    conv_weights = self.conv.weight.view(
        self.conv.weight.size(0), self.conv.weight.size(2)
    )

    if attn_metadata is None:
        # V1 profile run -- không đổi so với gốc
        Bx = (B * x).contiguous()
        hidden_states = C * Bx
        contextualized_states, _ = self.out_proj(hidden_states)
        return contextualized_states

    num_prefills = attn_metadata.num_prefills
    num_decodes = attn_metadata.num_decode_tokens
    num_prefill_tokens = attn_metadata.num_prefill_tokens
    has_prefill = num_prefills > 0
    has_decode = num_decodes > 0
    num_actual_tokens = num_decodes + num_prefill_tokens

    B_d, B_p = torch.split(B[:num_actual_tokens], [num_decodes, num_prefill_tokens], dim=0)
    C_d, C_p = torch.split(C[:num_actual_tokens], [num_decodes, num_prefill_tokens], dim=0)
    x_d, x_p = torch.split(x[:num_actual_tokens], [num_decodes, num_prefill_tokens], dim=0)
    conv_output_list = []

    if has_prefill:
        # NHÁNH PREFILL: giữ nguyên văn bản gốc, không tối ưu ở đây (ngoài phạm vi §10/§11)
        Bx_p = (B_p * x_p).transpose(0, 1)
        Bx = causal_conv1d_fn(
            Bx_p,
            conv_weights,
            self.conv.bias,
            activation=None,
            conv_states=conv_state,
            has_initial_state=has_initial_states_p,
            cache_indices=state_indices_tensor_p,
            metadata=attn_metadata,
            query_start_loc=query_start_loc_p,
        ).transpose(0, 1)[:num_prefill_tokens]
        y = C_p * Bx
        conv_output_list.append(y)

    if has_decode:
        # NHÁNH DECODE: fusion hẹp -- 1 kernel thay vì 3 (điểm khác biệt so với gốc)
        y = causal_conv1d_gated_update(
            B_d,
            C_d,
            x_d,
            conv_state,
            conv_weights,
            self.conv.bias,
            conv_state_indices=state_indices_tensor_d,
        )
        conv_output_list.insert(0, y)

    hidden_states = torch.vstack(conv_output_list)
    output[:num_actual_tokens], _ = self.out_proj(hidden_states)


def apply() -> None:
    if getattr(_sc_mod.ShortConv, _PATCH_APPLIED_FLAG, False):
        return
    _sc_mod.ShortConv.forward_cuda = _forward_cuda_fused
    setattr(_sc_mod.ShortConv, _PATCH_APPLIED_FLAG, True)
    print(
        "[patch_short_conv] ShortConv.forward_cuda PATCHED -- decode dùng "
        "causal_conv1d_gated_update (fusion hẹp, xem plan §10/§11). "
        "CHƯA CHẠY THỬ TRÊN GPU THẬT trước lần patch này.",
        flush=True,
    )
