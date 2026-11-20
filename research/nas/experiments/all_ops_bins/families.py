"""Concrete-family batching choices for the existing Qwen-style graph.

The host receives family IDs, never guesses from a TaskType or tensor width.
Each RMSNorm uses its own weights and bin, including the final readout norm.
All modes name the same families, so operation IDs stay stable.
"""
import os
import re

NEW_KINDS = ('norm', 'topk', 'embedding', 'add', 'silu', 'sum', 'router', 'attention',
             'lm_head', 'argmax')
MODES = {
    'baseline': set(),
    'norm': {'norm'},
    'topk': {'topk'},
    'norm_topk': {'norm', 'topk'},
    'all': set(NEW_KINDS),
}
READOUT = {'readout_norm': 'norm', 'readout_logits': 'lm_head', 'predicted_tokens': 'argmax'}
PROJECTIONS = {'gate_up': 0, 'down': 1, 'qkv': 2, 'projected': 3}
ROW_KINDS = {
    'input_norm': 'norm', 'post_norm': 'norm',
    'router_logits': 'router', 'routing_weights': 'topk',
    'activated': 'silu', 'combined': 'sum',
    'attention_residual': 'add', 'final': 'add', 'attention': 'attention',
}


def configure_families(graph, mode, layers, *, dense_batching='both'):
    """Build the checked manifest and the small host-initialization setting.

    This only describes binding/enablement. It does not modify native data edges,
    add events, or change slot ownership. Native family IDs come from the real
    generated graph, including families with several logical output tensors.
    """
    if mode not in MODES:
        raise ValueError(f'Unknown all-ops batching mode: {mode}')
    if dense_batching not in ('none', 'qkv', 'wo', 'both'):
        raise ValueError(f'Unknown dense batching mode: {dense_batching}')
    families = {}
    for data_id, node in enumerate(graph['all_data']):
        family = node['resident_task_id']
        name = node['outputs'][0]['base_ptr']
        row = families.setdefault(family, {'family_id': family, 'name': name, 'data_ids': []})
        if row['name'] != name:
            raise ValueError('One native family names different output allocations')
        row['data_ids'].append(data_id)

    readout_kinds = READOUT
    if any(row['name'] == 'last_hidden' for row in families.values()):
        # Older graphs gather to one row per slot before the readout. Their
        # final tasks keep those slot-indexed bindings and run as ordinary tasks.
        readout_kinds = dict.fromkeys(('last_hidden', *READOUT), 'ordinary')

    additions, manifest = [], []
    seen_readout = set()
    for family_id, row in sorted(families.items()):
        name = row['name']
        layer, kind, enabled, op_id = -1, 'ordinary', False, None
        if name in readout_kinds:
            seen_readout.add(name)
            kind = readout_kinds[name]
            enabled = kind in MODES[mode]
        elif name == 'embedded':
            kind = 'embedding'
            enabled = kind in MODES[mode]
        else:
            match = re.fullmatch(r'layer(\d+)_(.+)', name)
            if not match:
                raise ValueError(f'Unrecognized concrete family {family_id}: {name}')
            layer, role = int(match[1]), match[2]
            if layer >= layers:
                raise ValueError(f'Family layer {layer} exceeds configured layers={layers}')
            if role in PROJECTIONS:
                kind = role
                op_id = 4 * layer + PROJECTIONS[role]
                enabled = (role in ('gate_up', 'down') or dense_batching == 'both' or
                           role == 'qkv' and dense_batching == 'qkv' or
                           role == 'projected' and dense_batching == 'wo')
            else:
                kind = ROW_KINDS[role]
                enabled = kind in MODES[mode]
        if kind in NEW_KINDS:
            op_id = 4 * layers + len(additions)
            additions.append(f'{family_id}:{kind}:{layer}:{int(enabled)}')
        manifest.append(dict(row, layer=layer, kind=kind, enabled=enabled,
                             op_id=op_id, execution='binned' if enabled else 'ordinary'))

    if seen_readout != readout_kinds.keys():
        raise ValueError('The all-ops harness requires final norm, LM head, and argmax')
    os.environ['MIRAGE_BATCH_FAMILIES'] = ','.join(additions)
    return dict(mode=mode, dense_batching=dense_batching,
                setting=os.environ['MIRAGE_BATCH_FAMILIES'], families=manifest,
                ordinary_readout=sorted(row['name'] for row in manifest
                                        if row['name'] in readout_kinds and not row['enabled']))
