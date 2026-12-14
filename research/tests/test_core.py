"""Data-integrity and application behavior checks; no network required."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"scripts")]
import json
import tempfile
import unittest
from PIL import Image
from prepare_data import parse_labels, dhash
from detector import load_image, annotate, save_result

class CoreTests(unittest.TestCase):
    def test_class_mapping_and_nonfurniture_filter(self):
        rows = parse_labels("7 .5 .5 .3 .4\n4 .2 .2 .1 .1\n2 .5 .5 .1 .1")
        self.assertEqual([r[0] for r in rows],[4,2])

    def test_invalid_labels_fail(self):
        for bad in ("0 nan .5 .2 .2","0 .5 .5 -.2 .2","0 .5 .5 .2", "20 .5 .5 .2 .2"):
            with self.assertRaises(ValueError):
                parse_labels(bad)

    def test_rgba_image_and_export(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"runtime") as temp:
            path = Path(temp)/"input.png"
            Image.new("RGBA",(200,120),(255,255,255,128)).save(path)
            image = load_image(path)
            self.assertEqual(image.mode,"RGB")
            objects = [{"class_id":0,"class":"bed","label_ru":"Кровать","confidence":.9,"box_xyxy":[0,0,120,100]}]
            rendered = annotate(image,objects)
            self.assertEqual(rendered.size,image.size)
            self.assertNotEqual(rendered.tobytes(),image.tobytes())
            saved = save_result(rendered,objects,Path(temp)/"result.png",source=path,confidence=.35,elapsed_ms=10)
            self.assertTrue(saved.exists())
            self.assertEqual(json.loads(saved.with_suffix(".json").read_text(encoding="utf-8"))["detections"],objects)

    def test_empty_result(self):
        image = Image.new("RGB",(100,100),"white")
        self.assertEqual(annotate(image,[]).tobytes(),image.tobytes())

    def test_exif_orientation(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"runtime") as temp:
            path = Path(temp)/"rotated.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB",(40,20)).save(path,exif=exif)
            self.assertEqual(load_image(path).size,(20,40))

    @unittest.skipUnless((ROOT/"reports/dataset_manifest.json").exists(),"Dataset not prepared")
    def test_no_duplicate_group_crosses_splits(self):
        manifest = json.loads((ROOT/"reports/dataset_manifest.json").read_text(encoding="utf-8"))
        groups,hashes = {},{}
        for item in manifest:
            for mapping,key in ((groups,item["group"]),(hashes,item["sha256"])):
                self.assertEqual(mapping.setdefault(key,item["split"]),item["split"])
            self.assertTrue((ROOT/item["image"]).is_file())
        self.assertEqual(set(groups.values()),{"train","val","test"})

if __name__ == "__main__":
    unittest.main()
