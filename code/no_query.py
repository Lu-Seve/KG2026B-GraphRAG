"""Explicit zero knowledge context for empty patient queries, for both arms."""
import types
import torch

def install_no_query_guard(model):
    if getattr(model,'_task4_no_query_guard',False):return model
    attention=[m for name,m in model.named_modules() if name.endswith('_kg_attn')]
    if not attention:raise ValueError('No knowledge attention modules found')
    model._task4_empty_rows=None
    def zero_context(module,inputs,output):
        empty=model._task4_empty_rows
        if empty is None or not empty.any():return output
        value,weights=output
        value=torch.where(empty[:,None,None],torch.zeros_like(value),value)
        if weights is not None:weights=torch.where(empty.reshape(-1,*([1]*(weights.ndim-1))),torch.zeros_like(weights),weights)
        return value,weights
    for module in attention:module.register_forward_hook(zero_context)
    original=model.forward
    def guarded(self,x,kg_seq,kg_mask):
        empty=kg_mask.bool().all(dim=1)
        self._task4_empty_rows=empty
        safe=kg_mask.clone()
        safe[empty,0]=False
        try:return original(x,kg_seq,safe)
        finally:self._task4_empty_rows=None
    model.forward=types.MethodType(guarded,model)
    model._task4_no_query_guard=True
    return model
