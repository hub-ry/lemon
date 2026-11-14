"""AI flat-lay request building, caching and cost parsing (no network)."""

import base64
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import aigen


def item(name):
    return {"url": f"https://www.depop.com/products/{name}/",
            "image_url": f"https://media-photos.depop.com/{name}/P0.jpg",
            "title": name, "price": "$10.00"}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class AIGenTest(unittest.TestCase):
    def test_ordered_pieces_and_cap(self):
        pieces = {"shoes": item("s"), "bottom": item("b"), "layer": item("l"),
                  "top": item("t"), "bag": item("g"), "chain": item("c")}
        order = [slot for slot, _ in aigen.ordered_pieces(pieces)]
        self.assertEqual(order, ["top", "layer", "bottom", "shoes", "bag"])

    def test_prompt_mentions_layering_only_with_a_layer(self):
        with_layer = aigen.build_prompt([("top", item("t")), ("layer", item("l"))])
        self.assertIn("<IMAGE_1> is the outer layer", with_layer)
        self.assertIn("Layering", with_layer)
        self.assertNotIn("Layering", aigen.build_prompt([("top", item("t"))]))

    def test_missing_key_raises(self):
        with patch.dict(os.environ, {"XAI_API_KEY": ""}), \
                patch("aigen.load_dotenv"):
            with self.assertRaises(aigen.AIGenError):
                aigen.generate_flatlay([("top", item("t"))], Path("/nonexistent"))

    def test_generate_caches_and_reports_cost(self):
        payload = {"data": [{"b64_json": base64.b64encode(b"JPEG").decode()}],
                   "usage": {"cost_in_usd_ticks": 700_000_000}}
        pieces = [("top", item("t")), ("bottom", item("b"))]
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(os.environ, {"XAI_API_KEY": "test"}), \
                patch("urllib.request.urlopen",
                      return_value=FakeResponse(json.dumps(payload).encode())) as call:
            first = aigen.generate_flatlay(pieces, Path(tmp))
            second = aigen.generate_flatlay(pieces, Path(tmp))
            body = json.loads(call.call_args[0][0].data)
        self.assertEqual(call.call_count, 1)
        self.assertAlmostEqual(first["cost_usd"], 0.07)
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertEqual(len(body["images"]), 2)
        self.assertEqual(body["aspect_ratio"], "9:16")


if __name__ == "__main__":
    unittest.main()
