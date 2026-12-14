import unittest
from unittest.mock import patch
import json
import prompt_lab as prompts
import structured_output as tickets

class Checks(unittest.TestCase):
    def parse(self, code, priority="низкий"):
        obj = dict(category="инцидент", equipment_id=code, priority=priority, summary="Пример")
        return tickets.parse_ticket("Ответ: " + json.dumps(obj))

    def test_normalization(self):
        for code in ("KM-101", "км 101"):
            self.assertEqual(self.parse(code).equipment_id, "КМ-101")
        self.assertIsNone(self.parse(None).equipment_id)

    def test_bad_data(self):
        self.assertIsNone(self.parse("ГМ-9"))
        self.assertIsNone(self.parse("KM-101", "критический"))
        for raw in ["нет", "{bad}", "{}"]:
            self.assertIsNone(tickets.parse_ticket(raw))

    def test_categories(self):
        self.assertEqual(len(prompts.TICKETS), 12)
        self.assertEqual(prompts.pick_category("Инцидент? Категория: регламент."), "регламент")
        self.assertEqual(prompts.pick_category("не знаю"), "не определено")


if __name__ == "__main__":
    unittest.main(verbosity=2)
