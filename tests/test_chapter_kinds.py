import json
import tempfile
import unittest
from pathlib import Path

from automotive_graphrag.chapter_kinds import CACHE_FILE, system_chapter_tags

CATALOG = {"LAN.pdf": {1: "CAN FUNDAMENTAL", 2: "CAN"}, "CO.pdf": {1: "QR25DE", 2: "VQ35DE"}}


class ChapterKindTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        self.prompts: list[str] = []

    def ask(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return json.dumps({"kind": "systems" if "CAN" in prompt.rsplit("Tags:", 1)[1] else "versions", "reason": "r"})

    def test_kinds_are_asked_once_and_cached(self) -> None:
        for _ in range(2):
            self.assertEqual(system_chapter_tags(CATALOG, CATALOG, self.output, self.ask), ({"LAN.pdf"}, {}))
        self.assertEqual(len(self.prompts), 2)

    def test_changed_tags_are_asked_again(self) -> None:
        system_chapter_tags(["CO.pdf"], CATALOG, self.output, self.ask)
        system_chapter_tags(["CO.pdf"], {"CO.pdf": {1: "MR20", 2: "QR25"}}, self.output, self.ask)
        self.assertEqual(len(self.prompts), 2)

    def test_failure_drops_nothing_and_is_not_cached(self) -> None:
        def fail(_: str) -> str:
            raise RuntimeError("down")

        for ask in (fail, lambda _: '{"kind": "maybe"}', lambda _: "not json"):
            systems, errors = system_chapter_tags(["CO.pdf"], CATALOG, self.output, ask)
            self.assertEqual((systems, list(errors)), ({"CO.pdf"}, ["CO.pdf"]))
        self.assertFalse((self.output / CACHE_FILE).exists())


if __name__ == "__main__":
    unittest.main()
