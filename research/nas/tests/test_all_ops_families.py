"""CPU-only checks for explicit family IDs; does not emulate runtime execution."""
import importlib.util
import os
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'experiments/all_ops_bins/families.py'
spec = importlib.util.spec_from_file_location('all_ops_families', SOURCE)
families = importlib.util.module_from_spec(spec)
spec.loader.exec_module(families)


def graph(layers):
    names = ['embedded']
    for layer in range(layers):
        names += [f'layer{layer}_{name}' for name in (
            'input_norm', 'qkv', 'attention', 'projected', 'attention_residual',
            'post_norm', 'router_logits', 'routing_weights', 'gate_up',
            'activated', 'down', 'combined', 'final')]
    names += ['last_hidden', 'readout_norm', 'readout_logits', 'predicted_tokens']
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

    def test_modes_preserve_ids_and_ordinary_readout(self):
        expected = None
        for mode in families.MODES:
            manifest = families.configure_families(graph(2), mode, 2)
            ids = [(row['name'], row['op_id']) for row in manifest['families']]
            if expected is not None:
                self.assertEqual(ids, expected)
            expected = ids
            for row in manifest['families']:
                if row['name'] in families.READOUT:
                    self.assertFalse(row['enabled'])
                    self.assertIsNone(row['op_id'])
                if row['kind'] == 'norm':
                    self.assertEqual(row['enabled'], mode in ('norm', 'norm_topk', 'all'))
            named = {r['name']: r['op_id'] for r in manifest['families']}
            self.assertEqual(named['layer0_gate_up'], 0)
            self.assertEqual(named['layer1_projected'], 7)
            self.assertNotEqual(named['layer0_input_norm'], named['layer0_post_norm'])

    def test_48_layers_exceed_old_trace_identity(self):
        manifest = families.configure_families(graph(48), 'all', 48)
        self.assertGreater(max(r['op_id'] or 0 for r in manifest['families']), 255)
        self.assertEqual(sum(r['kind'] == 'norm' for r in manifest['families']), 96)

    def test_unknown_family_fails(self):
        native = graph(2)
        native['all_data'][0]['outputs'][0]['base_ptr'] = 'unexpected'
        with self.assertRaises(ValueError):
            families.configure_families(native, 'all', 2)


if __name__ == '__main__':
    unittest.main()
