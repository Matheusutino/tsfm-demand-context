"""Exact memory-bounded inference for one complete Moirai cluster task.

Moirai packs every variate of a task into one token sequence of length L
(variates x patches). Three installed components materialise L x L tensors:
the packed attention mask, the PackedStdScaler same-(sample, variate) matrix and,
in every layer, the binary variate attention bias. For one H&M cluster L reaches
~2e5 tokens, so these tensors cannot be allocated on a 32 GB GPU.

This inference-only adapter:
1. computes the PackedStdScaler statistics with per-(sample, variate) segment sums
   (same formula, double precision, without the L x L indicator);
2. passes the packing information as a lazy mask (sample ids only);
3. evaluates every attention layer in blocks of queries. For each block it builds
   the original boolean packing mask and the original binary variate bias on the
   fly and attends to ALL keys/values.
No key is pruned, no context is split, the pretrained weights are unchanged and
attention is not approximated. Equivalence to the installed implementation is
tested (scaler and complete module forward on real data).
"""
from dataclasses import dataclass
from types import MethodType


@dataclass
class LazyPackedMask:
    sample_id: "object"   # torch.Tensor [*batch, L]


def segment_loc_scale(target, observed_mask, sample_id, variate_id, correction, minimum_scale):
    """PackedStdScaler._get_loc_scale without the [L, L] same-id indicator."""
    import torch
    from uni2ts.common.torch_util import safe_div
    lead, L, d = target.shape[:-2], target.shape[-2], target.shape[-1]
    t = target.reshape(-1, L, d)
    o = observed_mask.reshape(-1, L, observed_mask.shape[-1]).to(t.dtype)
    s, v = sample_id.reshape(-1, L), variate_id.reshape(-1, L)
    loc_out = torch.empty((t.shape[0], L, 1), dtype=t.dtype, device=t.device)
    scale_out = torch.empty_like(loc_out)
    for r in range(t.shape[0]):
        key = s[r].to(torch.long) * (int(v[r].max()) + 1) + v[r].to(torch.long)
        _, inv = torch.unique(key, return_inverse=True)
        groups = int(inv.max()) + 1
        tobs = torch.zeros(groups, dtype=t.dtype, device=t.device).index_add_(0, inv, o[r].sum(-1))
        tsum = torch.zeros(groups, dtype=t.dtype, device=t.device).index_add_(0, inv, (t[r] * o[r]).sum(-1))
        loc = safe_div(tsum, tobs)[inv][:, None]
        sq = (((t[r] - loc) ** 2) * o[r]).sum(-1)
        var = torch.zeros(groups, dtype=t.dtype, device=t.device).index_add_(0, inv, sq)
        var = safe_div(var, tobs - correction)
        loc_out[r] = loc
        scale_out[r] = torch.sqrt(var + minimum_scale)[inv][:, None]
    loc_out = loc_out.reshape(*lead, L, 1)
    scale_out = scale_out.reshape(*lead, L, 1)
    loc_out[sample_id == 0] = 0
    scale_out[sample_id == 0] = 1
    return loc_out, scale_out


def install_blocked_packed_attention(module, chunk=256):
    import torch
    import torch.nn.functional as F
    from einops import rearrange, repeat
    from uni2ts.module.packed_scaler import PackedStdScaler
    from uni2ts.common.torch_util import mask_fill
    if chunk < 1:
        raise ValueError("query chunk must be positive")
    if getattr(module, "_blocked_packed_attention", False):
        return
    if isinstance(module.scaler, PackedStdScaler):
        sc = module.scaler
        sc._get_loc_scale = MethodType(lambda self, target, observed_mask, sample_id, variate_id:
            segment_loc_scale(target, observed_mask, sample_id, variate_id, self.correction, self.minimum_scale), sc)

    def module_forward(self, target, observed_mask, sample_id, time_id, variate_id, prediction_mask, patch_size):
        # Verbatim MoiraiModule.forward except the lazy packing mask.
        loc, scale = self.scaler(target, observed_mask * ~prediction_mask.unsqueeze(-1), sample_id, variate_id)
        scaled_target = (target - loc) / scale
        reprs = self.in_proj(scaled_target, patch_size)
        masked_reprs = mask_fill(reprs, prediction_mask, self.mask_encoding.weight)
        reprs = self.encoder(masked_reprs, LazyPackedMask(sample_id), time_id=time_id, var_id=variate_id)
        distr_param = self.param_proj(reprs, patch_size)
        return self.distr_output.distribution(distr_param, loc=loc, scale=scale)

    def attention_forward(self, query, key, value, attn_mask=None, query_var_id=None, kv_var_id=None,
                          query_time_id=None, kv_time_id=None):
        if attn_mask is not None and not isinstance(attn_mask, LazyPackedMask):
            raise TypeError("Blocked Moirai attention expects the lazy packing mask")
        # Projections, norms and head layout exactly as GroupedQueryAttention.forward.
        query, key, value = self.q_proj(query), self.k_proj(key), self.v_proj(value)
        query = self.q_norm(rearrange(query, "... q_len (group hpg dim) -> ... group hpg q_len dim",
                                      group=self.num_groups, hpg=self.heads_per_group))
        key = self.k_norm(repeat(key, "... kv_len (group dim) -> ... group hpg kv_len dim",
                                 group=self.num_groups, hpg=self.heads_per_group))
        value = repeat(value, "... kv_len (group dim) -> ... group hpg kv_len dim",
                       group=self.num_groups, hpg=self.heads_per_group)
        qv, kv = self._get_var_id(query, key, query_var_id, kv_var_id)
        qt, kt = self._get_time_id(query, key, query_time_id, kv_time_id)
        query, key = self._qk_proj(query, key, query_var_id=qv, kv_var_id=kv, query_time_id=qt, kv_time_id=kt)
        length = query.shape[-2]
        out = torch.empty_like(query)
        for start in range(0, length, chunk):
            end = min(length, start + chunk)
            qb = query[..., start:end, :]
            bias = 0
            if self.var_attn_bias is not None:
                bias = bias + self.var_attn_bias(qb, key, query_id=qv[..., start:end], kv_id=kv)
            if self.time_attn_bias is not None:
                bias = bias + self.time_attn_bias(qb, key, query_id=qt[..., start:end], kv_id=kt)
            mask = None
            if attn_mask is not None:
                sid = attn_mask.sample_id
                mask = rearrange(sid[..., start:end, None] == sid[..., None, :], "... q kv -> ... 1 1 q kv")
            if isinstance(bias, int):
                block_mask = mask
            else:
                block_mask = bias if mask is None else bias.masked_fill(mask.logical_not(), float("-inf"))
            out[..., start:end, :] = F.scaled_dot_product_attention(
                qb, key, value, attn_mask=block_mask, dropout_p=self.attn_dropout_p, scale=self.softmax_scale)
        out = rearrange(out, "... group hpg q_len dim -> ... q_len (group hpg dim)")
        return self.out_proj(out)

    module.forward = MethodType(module_forward, module)
    layers = [layer.self_attn for layer in module.encoder.layers]
    for attn in layers:
        attn.forward = MethodType(attention_forward, attn)
    module._blocked_packed_attention = True
    module._blocked_attention_layers = len(layers)
