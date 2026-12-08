"""Tensor dependencies by Qwen3 forward role."""


def tensors(phase, layer, role):
    # Tokens, positions and weights are external. Per-layer KV is versioned by phase.
    key = lambda name, s=layer: f'{phase}:{s}:{name}'
    prefill = phase == 'prefill'
    previous = 'prefill' if phase == 'decode1' else 'decode' + str(int(phase[-1])-1) if not prefill else ''
    pos = f'input:{phase}:positions'
    if role == 'embedding':
        return ([f'input:{phase}:token_ids', 'weight:embedding'], [key('embed')])
    if role == 'norm1':
        prefix = [key('embed', None)] if layer == 0 else [key('mlp_out', layer-1), key('res2', layer-1)]
        return (prefix + [f'weight:{layer}:norm1'], [key('n1'), key('res1')])
    if role == 'qkv': return ([key('n1'), f'weight:{layer}:qkv'], [key(x) for x in ('q_raw', 'k_raw', 'v_raw')])
    if role == 'qknorm': return ([key('q_raw'), key('k_raw'), f'weight:{layer}:qknorm'], [key('q_norm'), key('k_norm')])
    if role == 'rope': return ([key('q_norm'), key('k_norm'), pos, 'weight:rope'], [key('q'), key('k')])
    if role == 'kv_pack_k': return ([key('k')], [key('k_pack')])
    if role == 'kv_pack_v': return ([key('v_raw')], [key('v_pack')])
    if role == 'kv_store':
        items = [key('k'), key('v_raw')]
        if not prefill:
            items.append(f'{previous}:{layer}:kv')
        return (items, [key('kv')])
    if role == 'prefill_attention': return ([key('q'), key('k_pack'), key('v_pack')], [key('attn')])
    if role == 'decode_attention_tiles': return ([key('q'), key('kv')], [key('partial_attn'), key('partial_lse')])
    if role == 'decode_attention_reduce': return ([key('partial_attn'), key('partial_lse')], [key('attn')])
    if role == 'oproj': return ([key('attn'), f'weight:{layer}:oproj'], [key('proj')])
    if role == 'norm2': return ([key('proj'), key('res1'), f'weight:{layer}:norm2'], [key('res2'), key('n2')])
    if role == 'gate_up': return ([key('n2'), f'weight:{layer}:gate_up'] + ([key('gate_semaphore')] if not prefill else []), [key('gate')])
    if role == 'activation': return ([key('gate')], [key('activated')])
    if role == 'splitk_init': return ([], [key('semaphore')])
    if role == 'gate_splitk_init': return ([], [key('gate_semaphore')])
    if role == 'down': return ([key('activated'), f'weight:{layer}:down'] + ([key('semaphore')] if prefill else []), [key('mlp_out')])
    if role == 'final_norm': return ([key('mlp_out',35), key('res2',35), 'weight:final_norm'], [key('normalized')])
    if role == 'logit_meta': return (['input:logit_indices'], [key('logit_meta')])
    if role == 'logit_scan_init': return ([], [key('scan_init')])
    if role == 'logit_scan': return ([key('logit_meta'), key('scan_init')], [key('scan')])
    if role == 'logit_select_index': return ([key('scan')], [key('indices')])
    if role == 'logit_gather': return ([key('normalized'), key('indices')], [key('last_hidden')])
    if role == 'logits': return ([key('last_hidden' if prefill else 'normalized'), 'weight:logits'], [key('logits_raw')])
    if role in ('logit_cast', 'logit_softcap'): return ([key('logits_raw')], [key('logits')])
    raise ValueError(role)
