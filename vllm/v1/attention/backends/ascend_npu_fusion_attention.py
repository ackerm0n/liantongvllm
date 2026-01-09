"""Ascend NPU attention backend using torch_npu.npu_fusion_attention.

This backend is designed for vLLM V1 (metadata builders + KV cache).
It keeps vLLM KV cache semantics (slot_mapping + block_table), while using
Ascend's fused attention kernel where practical.

Notes:
- We do not pass an explicit `atten_mask` to `npu_fusion_attention` because
  some torch_npu/CANN versions require a fixed-size mask (e.g. [2048, 2048])
  and fail on dynamic shapes.
- For very small query lengths (typical decode), we use a lightweight
  matmul/softmax attention over gathered K/V to avoid doing an O(L^2) fused
  attention over the full sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from vllm.attention.backends.abstract import (AttentionBackend, AttentionImpl,
                                              AttentionLayer,
                                              AttentionMetadata, AttentionType)
from vllm.logger import init_logger
from vllm.v1.attention.backends.utils import (AttentionCGSupport,
                                              AttentionMetadataBuilder,
                                              CommonAttentionMetadata)
from vllm.v1.kv_cache_interface import AttentionSpec

logger = init_logger(__name__)


@dataclass
class AscendNPUFusionAttentionMetadata(AttentionMetadata):
    # Total number of tokens excluding padding.
    num_actual_tokens: int

    # Query packing information.
    max_query_len: int
    query_start_loc: torch.Tensor
    query_start_loc_cpu: torch.Tensor

    # KV cache / sequence information.
    max_seq_len: int
    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor

    causal: bool = True


class AscendNPUFusionAttentionMetadataBuilder(
        AttentionMetadataBuilder[AscendNPUFusionAttentionMetadata]):
    """Build per-layer metadata from CommonAttentionMetadata.

    This builder does not reorder the batch.
    """

    cudagraph_support = AttentionCGSupport.NEVER

    def __init__(self, kv_cache_spec: AttentionSpec, layer_names: list[str],
                 vllm_config, device: torch.device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def reorder_batch(self, input_batch, scheduler_output) -> bool:  # noqa: ANN001
        return False

    def build(self,
              common_prefix_len: int,
              common_attn_metadata: CommonAttentionMetadata,
              fast_build: bool = False) -> AscendNPUFusionAttentionMetadata:
        return AscendNPUFusionAttentionMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            max_query_len=common_attn_metadata.max_query_len,
            query_start_loc=common_attn_metadata.query_start_loc,
            query_start_loc_cpu=common_attn_metadata.query_start_loc_cpu,
            max_seq_len=common_attn_metadata.max_seq_len,
            seq_lens=common_attn_metadata.seq_lens,
            seq_lens_cpu=common_attn_metadata.seq_lens_cpu,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            causal=common_attn_metadata.causal,
        )


class AscendNPUFusionAttentionBackend(AttentionBackend):
    """Attention backend for Ascend NPU using torch_npu fusion attention."""

    accept_output_buffer: bool = True

    @classmethod
    def get_supported_dtypes(cls) -> list[torch.dtype]:
        # torch_npu kernels commonly support fp16/bf16.
        return [torch.float16, torch.bfloat16]

    @classmethod
    def validate_head_size(cls, head_size: int) -> None:
        # Be permissive; exact constraints depend on device/kernel version.
        if head_size <= 0:
            raise ValueError("head_size must be positive")

    @staticmethod
    def get_name() -> str:
        return "ASCEND_NPU_FUSION_ATTENTION"

    @staticmethod
    def get_impl_cls() -> type["AscendNPUFusionAttentionImpl"]:
        return AscendNPUFusionAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type[AttentionMetadata]:
        return AscendNPUFusionAttentionMetadata

    @staticmethod
    def get_builder_cls() -> type["AscendNPUFusionAttentionMetadataBuilder"]:
        return AscendNPUFusionAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        # Use a simple 5D cache layout similar to FlashAttention:
        # (2, num_blocks, block_size, num_kv_heads, head_size)
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_kv_cache_stride_order() -> tuple[int, ...]:
        # Keep default stride order.
        return (0, 1, 2, 3, 4)


def _write_to_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write new K/V into a 5D KV cache using slot_mapping.

    Args:
        key: (num_tokens, num_kv_heads, head_size)
        value: (num_tokens, num_kv_heads, head_size)
        kv_cache: (2, num_blocks, block_size, num_kv_heads, head_size)
        slot_mapping: (num_tokens,) mapping each token to a physical slot.
    """
    if kv_cache.numel() == 0:
        return

    # kv_cache[0] = key_cache, kv_cache[1] = value_cache
    key_cache, value_cache = kv_cache.unbind(0)
    slots = slot_mapping.reshape(-1).to(torch.long)
    # Flatten to (num_blocks * block_size, num_kv_heads, head_size)
    flat_k = key_cache.view(-1, key_cache.shape[2], key_cache.shape[3])
    flat_v = value_cache.view(-1, value_cache.shape[2], value_cache.shape[3])

    flat_k.index_copy_(0, slots, key)
    flat_v.index_copy_(0, slots, value)


def _gather_kv(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather dense K/V for one request from a paged 5D KV cache.

    Returns:
        k: (seq_len, num_kv_heads, head_size)
        v: (seq_len, num_kv_heads, head_size)
    """
    key_cache, value_cache = kv_cache.unbind(0)
    block_size = key_cache.shape[1]

    pos = torch.arange(seq_len, device=block_table_row.device, dtype=torch.long)
    block_offsets = pos % block_size
    block_indices_in_table = torch.div(pos, block_size, rounding_mode="floor")

    physical_blocks = block_table_row.index_select(0, block_indices_in_table)

    slots = physical_blocks * block_size + block_offsets
    flat_k = key_cache.view(-1, key_cache.shape[2], key_cache.shape[3])
    flat_v = value_cache.view(-1, value_cache.shape[2], value_cache.shape[3])

    k = flat_k.index_select(0, slots)
    v = flat_v.index_select(0, slots)
    return k, v


def _repeat_kv_for_gqa(
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if num_heads == num_kv_heads:
        return k, v
    repeat_factor = num_heads // num_kv_heads
    k = k.repeat_interleave(repeat_factor, dim=1)
    v = v.repeat_interleave(repeat_factor, dim=1)
    return k, v


def _manual_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    query_abs_start: int,
    causal: bool,
) -> torch.Tensor:
    """Manual attention for one request.

    Shapes:
      q: (q_len, num_heads, head_size)
      k,v: (kv_len, num_heads, head_size)
    Returns:
      out: (q_len, num_heads, head_size)
    """
    # (num_heads, q_len, head_size)
    qh = q.transpose(0, 1)
    kh = k.transpose(0, 1)
    vh = v.transpose(0, 1)

    # (num_heads, q_len, kv_len)
    scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale

    if causal:
        q_len = q.shape[0]
        kv_len = k.shape[0]
        # Absolute positions for each query token.
        q_abs = torch.arange(q_len, device=q.device, dtype=torch.long) + query_abs_start
        k_pos = torch.arange(kv_len, device=q.device, dtype=torch.long)
        # Mask keys strictly after the query absolute position.
        mask = k_pos[None, :] > q_abs[:, None]
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vh)  # (num_heads, q_len, head_size)
    return out.transpose(0, 1).contiguous()


class AscendNPUFusionAttentionImpl(AttentionImpl[AscendNPUFusionAttentionMetadata]):

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: Optional[list[float]],
        sliding_window: Optional[int],
        kv_cache_dtype: str,
        logits_soft_cap: Optional[float] = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: Optional[str] = None,
    ) -> None:
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("KV sharing is not supported.")
        if alibi_slopes is not None:
            raise NotImplementedError("ALiBi is not supported in this backend.")
        if sliding_window is not None:
            raise NotImplementedError(
                "Sliding window is not supported in this backend.")
        if logits_soft_cap is not None:
            logger.warning_once(
                "Ascend NPU fusion attention backend does not support logits soft cap. "
                "Outputs may be slightly off.")

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.attn_type = attn_type

        # Heuristics: use fused attention when query length is large enough.
        self._min_q_len_for_fused = 64
        # Conservative limit observed in some kernels.
        self._max_seq_len_for_fused = 2048

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AscendNPUFusionAttentionMetadata,
        output: Optional[torch.Tensor] = None,
        output_scale: Optional[torch.Tensor] = None,
        output_block_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."

        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not supported for this backend")

        if attn_metadata is None:
            return output

        if self.attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "AscendNPUFusionAttentionImpl currently supports decoder self-attention only.")

        num_actual_tokens = attn_metadata.num_actual_tokens

        # Write new K/V into the paged KV cache.
        if kv_cache.numel() > 0 and key is not None and value is not None:
            _write_to_kv_cache(key[:num_actual_tokens], value[:num_actual_tokens],
                               kv_cache, attn_metadata.slot_mapping)

        # Import torch_npu lazily; this file may be imported on non-NPU systems.
        try:
            import torch_npu  # type: ignore
            has_torch_npu = True
        except Exception:
            has_torch_npu = False

        query_start_loc_cpu = attn_metadata.query_start_loc_cpu
        seq_lens_cpu = attn_metadata.seq_lens_cpu
        block_table = attn_metadata.block_table
        causal = bool(attn_metadata.causal)

        # Fill outputs request-by-request.
        for req_idx in range(attn_metadata.seq_lens_cpu.shape[0]):
            q_start = int(query_start_loc_cpu[req_idx].item())
            q_end = int(query_start_loc_cpu[req_idx + 1].item())
            q_len = q_end - q_start
            if q_len <= 0:
                continue

            seq_len = int(seq_lens_cpu[req_idx].item())
            if seq_len <= 0:
                continue

            q_req = query[q_start:q_end]  # (q_len, num_heads, head_size)

            # Gather K/V for this request.
            k_req_kv, v_req_kv = _gather_kv(kv_cache, block_table[req_idx],
                                            seq_len)
            k_req, v_req = _repeat_kv_for_gqa(k_req_kv, v_req_kv, self.num_heads,
                                              self.num_kv_heads)

            # Decide whether to use fused attention.
            use_fused = (has_torch_npu and causal
                         and seq_len <= self._max_seq_len_for_fused
                         and q_len >= self._min_q_len_for_fused)

            if use_fused:
                # Align query positions to absolute positions by left-padding.
                pad_len = seq_len - q_len
                if pad_len < 0:
                    # Should not happen; fall back.
                    use_fused = False
                else:
                    q_full = torch.zeros(
                        (seq_len, self.num_heads, self.head_size),
                        device=q_req.device,
                        dtype=q_req.dtype,
                    )
                    q_full[pad_len:, :, :] = q_req

                    q_bnsd = q_full.permute(1, 0, 2).unsqueeze(0).contiguous()
                    k_bnsd = k_req.permute(1, 0, 2).unsqueeze(0).contiguous()
                    v_bnsd = v_req.permute(1, 0, 2).unsqueeze(0).contiguous()

                    head_num = q_bnsd.shape[1]

                    try:
                        out_bnsd = torch_npu.npu_fusion_attention(
                            q_bnsd,
                            k_bnsd,
                            v_bnsd,
                            head_num,
                            input_layout="BNSD",
                            pse=None,
                            atten_mask=None,
                            scale=float(self.scale),
                            pre_tockens=2147483647,
                            next_tockens=2147483647,
                            keep_prob=1,
                            sparse_mode=2,
                        )[0]
                        out_full = out_bnsd.squeeze(0).permute(1, 0,
                                                              2).contiguous()
                        out_req = out_full[pad_len:, :, :]
                    except Exception as e:
                        logger.warning_once(
                            "torch_npu.npu_fusion_attention failed; falling back to manual attention. Error: %s",
                            str(e))
                        use_fused = False

            if not use_fused:
                # Manual attention supports any (q_len, seq_len) and keeps
                # correct causal behavior for chunked prefill and decode.
                query_abs_start = seq_len - q_len
                out_req = _manual_causal_attention(q_req, k_req, v_req,
                                                   self.scale,
                                                   query_abs_start,
                                                   causal=causal)

            output[q_start:q_end].copy_(out_req)

        return output
