import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zipfile

import numpy as np
from safetensors.numpy import save

from training.backbone import name_for, unpack_planes
from training.export import export_runtime, patched_spans, verify_changes
from training.layout import (BASE, CONFIG, REPO, TARGETS, WEIGHTS, Slot, fresh_adapter,
                             group_size, layout_slots, load_adapter)


class TestPackedWeights(unittest.TestCase):
    def test_compact_has_no_adapter_offsets_and_starts_with_zero_update(self):
        layout = {"blocks": [None] * 26, "decoder": {},
                  "encoder": {"layout": {}, "adapter_bytes": 0}}
        slots = layout_slots(layout)
        self.assertTrue(all(slot.offset is None for group in slots for slot in group))
        init = fresh_adapter(slots, 12)
        self.assertEqual(init.sha256, fresh_adapter(slots, 12).sha256)
        self.assertNotEqual(init.sha256, fresh_adapter(slots, 13).sha256)
        self.assertEqual(len(init.tensors), 128)
        self.assertEqual(sum(t.size for t in init.tensors.values()), 1769472)
        for name, x in init.tensors.items():
            self.assertEqual(x.dtype, np.dtype("<f4"))
            self.assertEqual(np.any(x != 0), name.endswith(".lora_A.weight"))
        layout["decoder"]["unexpected.lora_A.weight"] = [0, None]
        with self.assertRaisesRegex(ValueError, "Unknown adapter"):
            layout_slots(layout)
        with self.assertRaisesRegex(ValueError, "no adapter slots"):
            export_runtime(SimpleNamespace(compact=True), None, None, False)

    def test_plane_layout_independently(self):
        # The reference packs one 8-value column into a little-endian integer.
        for bits, group in ((4, 32), (5, 32), (6, 64)):
            self.assertEqual(group_size(bits), group)
            shift = 1 << (bits - 1)
            expected = np.arange(512, dtype=np.int16) % (2 * shift) - shift
            packed = np.empty((2, bits, 32), np.uint8)
            for block, mat in enumerate(expected.reshape(2, 8, 32)):
                for j, column in enumerate(mat.T):
                    encoded = sum((int(v) + shift) << (lane * bits) for lane, v in enumerate(column))
                    packed[block, :, j] = list(encoded.to_bytes(bits, "little"))
            np.testing.assert_array_equal(unpack_planes(packed.ravel(), bits), expected)
        with self.assertRaisesRegex(ValueError, "bits"):
            group_size(3)

    def test_parameter_names(self):
        self.assertEqual(name_for("d.layers.3.cross_attention.v_proj.weight"),
                         "model.decoder.layers.3.encoder_attn.v_proj.weight")
        self.assertEqual(name_for("e.conv.batch_norm.running_mean", 17),
                         "model.encoder.layers.17.conv.norm.running_mean")

    def test_candidate_range_checks(self):
        slot = Slot("x", 4, (1, 1))
        old = b"test" + bytes(4) + b"tail"
        adapter = SimpleNamespace(tensors={"x": np.ones((1, 1), "<f4")})
        new = b"".join(patched_spans(old, [slot], adapter))
        self.assertEqual(new, b"test\x00\x00\x80?tail")

        def fake(data):
            return SimpleNamespace(layout={"blocks": [[len(data), ""]]},
                                   slots=[[slot]], blocks=lambda: iter([(0, data)]))

        self.assertEqual(verify_changes(fake(old), fake(old)), 0)
        self.assertEqual(verify_changes(fake(old), fake(new)), 1)
        for bad in (b"!" + new[1:], new[:-1] + b"!"):
            with self.assertRaisesRegex(ValueError, "Unexpected change"):
                verify_changes(fake(old), fake(bad))

    def test_adapter_files_and_validation(self):
        config = dict(peft_type="LORA", bias="none", base_model_name_or_path=REPO,
                      target_modules=TARGETS, r=16, lora_alpha=32)
        slots = [[Slot("x", 0, (1, 2))]]
        arr = np.array([[1, 2]], dtype="<f4")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / CONFIG).write_text(json.dumps(config), encoding="utf-8")
            (root / WEIGHTS).write_bytes(save({"x": arr}))
            base = load_adapter(root, slots)
            (root / BASE).write_text("1" * 64, encoding="ascii")
            self.assertEqual(load_adapter(root, slots, native_sha="1"*64).sha256, base.sha256)
            with self.assertRaisesRegex(ValueError, "different native.json"):
                load_adapter(root, slots, native_sha="2"*64)
            path = root / "seed.zip"
            with zipfile.ZipFile(path, "w") as z:
                for name in (CONFIG, WEIGHTS):
                    z.write(root / name, name)
            self.assertEqual(load_adapter(path, slots).sha256, base.sha256)
            for values in ({"bad": arr}, {"x": arr.T.copy()}, {"x": arr * np.nan}):
                (root / WEIGHTS).write_bytes(save(values))
                with self.assertRaises(ValueError):
                    load_adapter(root, slots)
            (root / WEIGHTS).write_bytes(save({"x": arr}))
            (root / CONFIG).write_text(json.dumps(dict(config, r=32)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "PEFT field r"):
                load_adapter(root, slots)


if __name__ == "__main__":
    unittest.main()
