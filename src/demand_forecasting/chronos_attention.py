"""Exact query-blocked group attention, with every key/value retained.

The official encoder allocates an N x N group mask even when all N series belong
to one group. This inference-only adapter represents that mask lazily and evaluates
attention in blocks of queries. It does NOT split the context into independent
batches, prune keys, alter the pretrained weights, or approximate attention.
Numerical equivalence to the installed Chronos-2 implementation is tested.
"""
from dataclasses import dataclass
from types import MethodType
import torch
from torch.nn import functional as F


@dataclass
class LazyGroupMask:
    group_ids: torch.Tensor
    valid: torch.Tensor
    floating_type: torch.dtype


def install_query_blocking(model,chunk,feedforward_chunk=512):
    from chronos.chronos2.layers import AttentionOutput,GroupSelfAttention,FeedForward
    if chunk<1:
        raise ValueError("query_chunk must be positive")
    if getattr(model,"_hm_query_blocking",False):
        return
    def lazy_mask(_self,group_ids,attention_mask,floating_type):
        dtype=attention_mask.dtype if attention_mask.is_floating_point() else floating_type
        return LazyGroupMask(group_ids,attention_mask,dtype)
    model.encoder._construct_and_invert_group_time_mask=MethodType(lazy_mask,model.encoder)

    def group_forward(self,hidden_states,attention_mask,output_attentions=False):
        if output_attentions or self.training:
            raise ValueError("Blocked group attention supports frozen inference only")
        mask=attention_mask
        if not isinstance(mask,LazyGroupMask):
            raise TypeError("Lazy mask expected")
        h=hidden_states.transpose(0,1)  # [time, series, hidden]
        normed=self.layer_norm(h)
        a=self.self_attention
        t,n,_=normed.shape
        def heads(x):
            return x.reshape(t,n,a.n_heads,a.kv_proj_dim).permute(0,2,1,3)
        q,k,v=heads(a.q(normed)),heads(a.k(normed)),heads(a.v(normed))
        out=torch.empty((t,a.n_heads,n,a.kv_proj_dim),dtype=q.dtype,device=q.device)
        unmasked=bool((mask.group_ids==mask.group_ids[0]).all() and (mask.valid==1).all())
        for start in range(0,n,chunk):
            end=min(n,start+chunk)
            additive=None
            if not unmasked:
                same=mask.group_ids[start:end,None]==mask.group_ids[None,:]
                valid=same[None,:,:]*mask.valid.T[:,None,:]
                # Match the original finite minimum, including entirely masked rows.
                additive=((1-valid.to(mask.floating_type))*torch.finfo(mask.floating_type).min)[:,None]
            out[:,:,start:end]=F.scaled_dot_product_attention(q[:,:,start:end],k,v,
                attn_mask=additive,dropout_p=0.0,scale=1.0)
        mixed=out.permute(0,2,1,3).reshape(t,n,a.inner_dim)
        result=h+self.dropout(a.o(mixed))
        return AttentionOutput(hidden_states=result.transpose(0,1),attn_weights=None)
    for layer in model.modules():
        if isinstance(layer,GroupSelfAttention):
            layer.forward=MethodType(group_forward,layer)
        elif isinstance(layer,FeedForward):
            def pointwise_forward(self,hidden_states):
                if self.training:
                    raise ValueError("Pointwise blocking supports frozen inference only")
                if len(hidden_states)<=feedforward_chunk:
                    return hidden_states+self.dropout(self.mlp(self.layer_norm(hidden_states)))
                output=torch.empty_like(hidden_states)
                for start in range(0,len(hidden_states),feedforward_chunk):
                    h=hidden_states[start:start+feedforward_chunk]
                    output[start:start+feedforward_chunk]=h+self.dropout(self.mlp(self.layer_norm(h)))
                return output
            layer.forward=MethodType(pointwise_forward,layer)
    model._hm_query_blocking=True
