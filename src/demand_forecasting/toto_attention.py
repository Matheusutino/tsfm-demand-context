"""Exact memory-bounded variate attention for one complete Toto cluster task.

The installed Toto decoder always materialises an additive variate mask of shape
[..., time, 1, n, n] (0 for equal group ids, -inf otherwise). This study passes one
complete cluster per task, so at every time step all n variates share the same id
(left-padded patches are padded identically for all members). The mask is then
identically zero; adding it does not change any attention logit, but it costs
O(n^2) memory per time step and prevents PyTorch's memory-efficient SDPA kernel.

This adapter changes one branch only: when the ids of all variates are equal at
every time step, no variate mask is passed. Toto's variate layers are non-causal
both with an explicit mask and without one (`is_causal = not is_variate_layer if
attn_mask is None else False`). The time mask is produced by the installed method
itself, and tasks whose ids differ across variates keep the original variate mask.
Weights, inputs and attention keys/values are unchanged; equivalence to the
installed implementation is tested.
"""
from types import MethodType


def install_shared_group_variate_attention(model):
    decoders = [m for m in model.modules() if hasattr(m, "_sdpa_kwargs") and hasattr(m, "_if_variate_layer")]
    if not decoders:
        raise RuntimeError("Toto decoder with _sdpa_kwargs not found; check the pinned toto-2 revision")
    for decoder in decoders:
        if getattr(decoder, "_shared_group_variate_attention", False):
            continue
        original = decoder._sdpa_kwargs

        def sdpa_kwargs(self, state, time_ids, group_ids, has_missing_values=True, _original=original):
            q_len = state.shape[-2]
            if group_ids is not None and group_ids.shape[-2] > 1:
                ids = group_ids[..., -q_len:]
                if bool((ids == ids[..., :1, :]).all()):
                    # Time mask from the installed method on ONE representative variate
                    # (identical for every member), broadcast back to all members.
                    n = group_ids.shape[-2]
                    rep_time = time_ids[..., :1, :] if time_ids is not None and time_ids.dim() >= 2 and time_ids.shape[-2] == n else time_ids
                    time_kwargs, _ = _original(state[..., :1, :, :], rep_time, group_ids[..., :1, :], has_missing_values)
                    if "attn_mask" in time_kwargs:
                        mask = time_kwargs["attn_mask"]                       # [(* 1), 1, s1, s2]
                        lead = state.shape[:-3]
                        mask = mask.reshape(*lead, 1, *mask.shape[1:]).expand(*lead, n, *mask.shape[1:])
                        time_kwargs = {"attn_mask": mask.reshape(-1, *mask.shape[-3:]).contiguous()}
                    return time_kwargs, {}
            return _original(state, time_ids, group_ids, has_missing_values)

        decoder._sdpa_kwargs = MethodType(sdpa_kwargs, decoder)
        decoder._shared_group_variate_attention = True
    return len(decoders)
