"""Concrete-family batching choices for the existing Qwen-style graph.

The host receives family IDs, never guesses from a TaskType or tensor width.
That distinction keeps the final RMSNorm ordinary while transformer RMSNorms
can be binned. All modes name the same families, so operation IDs stay stable.
"""
import os
import re

NEW_KINDS = ('norm', 'topk', 'embedding', 'add', 'silu', 'sum', 'router', 'attention')
MODES = {
    'baseline': set(),
    'norm': {'norm'},
    'topk': {'topk'},
    'norm_topk': {'norm', 'topk'},
    'all': set(NEW_KINDS),
}
READOUT = {'last_hidden', 'readout_norm', 'readout_logits', 'predicted_tokens'}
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

    additions, manifest = [], []
    seen_readout = set()
    for family_id, row in sorted(families.items()):
        name = row['name']
        layer, kind, enabled, op_id = -1, 'ordinary', False, None
        if name in READOUT:
            seen_readout.add(name)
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

    required = {'readout_norm', 'readout_logits', 'predicted_tokens'}
    if not required <= seen_readout:
        raise ValueError('The all-ops harness must retain its ordinary readout families')
    for row in manifest:
        if row['name'] in READOUT:
            assert row['op_id'] is None and row['execution'] == 'ordinary'
    os.environ['MIRAGE_BATCH_FAMILIES'] = ','.join(additions)
    return dict(mode=mode, dense_batching=dense_batching,
                setting=os.environ['MIRAGE_BATCH_FAMILIES'], families=manifest,
                ordinary_readout=sorted(seen_readout))
