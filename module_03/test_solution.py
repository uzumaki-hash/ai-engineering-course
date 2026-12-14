import unittest
from unittest.mock import patch
import generate_corpus as gen
import parse_documents as pdf
import ingestion as ing
import vector_store as vs
from unittest.mock import MagicMock

class Checks(unittest.TestCase):
    def test_sources(self):
        self.assertFalse(pdf.unfilled_sources())
        self.assertEqual(pdf.clean_text(" a  b\n\n\n c\t  d "), "a b\n\nc d")
        self.assertFalse(pdf.has_text_layer("12", 0))
        self.assertFalse(pdf.has_text_layer("12", 1))
        self.assertTrue(pdf.has_text_layer("x"*400, 2))

    def test_generation(self):
        self.assertEqual(gen.validate_equipment_id("KM-101"), "КМ-101")
        self.assertIsNone(gen.validate_equipment_id("ЗЗ-999"))
        self.assertEqual(gen.extract_json_array("Ответ: [1, [2]] конец"), [1,[2]])
        self.assertIsNone(gen.extract_json_array("[... ]"))

    def test_overlap(self):
        parts = ing.chunk_text("абвгд"*100,200,50)
        self.assertEqual(list(map(len,parts)),[200,200,200,50])
        self.assertEqual(parts[0][-50:],parts[1][:50])
        self.assertEqual(ing.chunk_text("  ",2,0),[])
        for overlap in [-1,2,3]:
            with self.assertRaises(ValueError):
                ing.chunk_text("x",2,overlap)

    def test_filter(self):
        client, model = MagicMock(), MagicMock()
        vs.search(client,model,"q","alias","регламент")
        args = client.query_points.call_args.kwargs
        self.assertEqual(args["query_filter"].must[0].match.value, "регламент")


if __name__ == "__main__":
    unittest.main(verbosity=2)
