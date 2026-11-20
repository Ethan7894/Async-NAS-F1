"""CPU-only checks for explicit family IDs; does not emulate runtime execution."""
import importlib.util
import os
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'experiments/all_ops_bins/families.py'
spec = importlib.util.spec_from_file_location('all_ops_families', SOURCE)
families = importlib.util.module_from_spec(spec)
spec.loader.exec_module(families)


def graph(layers, *, gather_last=False):
    names = ['embedded']
    for layer in range(layers):
        names += [f'layer{layer}_{name}' for name in (
            'input_norm', 'qkv', 'attention', 'projected', 'attention_residual',
            'post_norm', 'router_logits', 'routing_weights', 'gate_up',
            'activated', 'down', 'combined', 'final')]
    if gather_last:
        names.append('last_hidden')
    names += ['readout_norm', 'readout_logits', 'predicted_tokens']
    return {'all_data': [dict(resident_task_id=family,
                              outputs=[{'base_ptr': name}])
                         for family, name in enumerate(names) for slot in range(16)]}


class FamilyManifestTests(unittest.TestCase):
    def setUp(self):
        self.previous = os.environ.get('MIRAGE_BATCH_FAMILIES')

    def tearDown(self):
        if self.previous is None:
            os.environ.pop('MIRAGE_BATCH_FAMILIES', None)
        else:
            os.environ['MIRAGE_BATCH_FAMILIES'] = self.previous

    def test_modes_preserve_ids_and_bind_readout_by_family(self):
        expected = None
        for mode in families.MODES:
            manifest = families.configure_families(graph(2), mode, 2)
            ids = [(row['name'], row['op_id']) for row in manifest['families']]
            if expected is not None:
                self.assertEqual(ids, expected)
            expected = ids
            for row in manifest['families']:
                if row['name'] == 'predicted_tokens':
                    self.assertEqual(row['kind'], 'argmax')
                    self.assertEqual(row['enabled'], mode == 'all')
                    self.assertIsNotNone(row['op_id'])
                if row['kind'] == 'norm':
                    self.assertEqual(row['enabled'], mode in ('norm', 'norm_topk', 'all'))
            named = {r['name']: r['op_id'] for r in manifest['families']}
            self.assertEqual(named['layer0_gate_up'], 0)
            self.assertEqual(named['layer1_projected'], 7)
            self.assertNotEqual(named['layer0_input_norm'], named['layer0_post_norm'])
            self.assertNotEqual(named['readout_norm'], named['layer0_input_norm'])
            self.assertNotEqual(named['readout_logits'], named['readout_norm'])
            self.assertNotEqual(named['predicted_tokens'], named['readout_logits'])
            lm_head = next(r for r in manifest['families'] if r['name'] == 'readout_logits')
            self.assertEqual(lm_head['kind'], 'lm_head')
            self.assertEqual(lm_head['enabled'], mode == 'all')
            if mode == 'all':
                self.assertEqual(manifest['ordinary_readout'], [])

    def test_48_layers_exceed_old_trace_identity(self):
        manifest = families.configure_families(graph(48), 'all', 48)
        self.assertGreater(max(r['op_id'] or 0 for r in manifest['families']), 255)
        self.assertEqual(sum(r['kind'] == 'norm' for r in manifest['families']), 97)
        self.assertEqual(sum(r['kind'] == 'argmax' for r in manifest['families']), 1)

    def test_explicit_gather_keeps_the_old_slot_indexed_readout(self):
        manifest = families.configure_families(graph(2, gather_last=True), 'all', 2)
        self.assertEqual(manifest['ordinary_readout'],
                         ['last_hidden', 'predicted_tokens', 'readout_logits', 'readout_norm'])
        self.assertTrue(all(row['op_id'] is None for row in manifest['families']
                            if row['name'] in manifest['ordinary_readout']))

    def test_unknown_family_fails(self):
        native = graph(2)
        native['all_data'][0]['outputs'][0]['base_ptr'] = 'unexpected'
        with self.assertRaises(ValueError):
            families.configure_families(native, 'all', 2)


if __name__ == '__main__':
    unittest.main()
