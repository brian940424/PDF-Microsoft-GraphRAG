import tempfile
import unittest
from pathlib import Path

from automotive_graphrag.app import project_table_rows
from automotive_graphrag.projects import ProjectStore


class AdminProjectTableTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store = ProjectStore(Path(self.temporary_directory.name) / "projects")
        for project_id in ("A-INDEXED", "B-STALE", "C-DISABLED"):
            self.store.create(
                project_id=project_id,
                display_name=project_id,
                vehicle_name="L33",
                manual_version="SM3E",
            )
        self.store.update_status("A-INDEXED", "INDEXED")
        self.store.update_status("B-STALE", "STALE")
        self.store.update_status("C-DISABLED", "INDEXED")
        self.store.set_enabled("C-DISABLED", False)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_enabled_column_shows_whether_the_portal_can_query_the_project(self) -> None:
        enabled_by_id = {row[0]: row[4] for row in project_table_rows(self.store)}

        self.assertEqual(enabled_by_id, {"A-INDEXED": True, "B-STALE": False, "C-DISABLED": False})
        self.assertEqual(
            {project.project_id for project in self.store.queryable_projects()},
            {project_id for project_id, enabled in enabled_by_id.items() if enabled},
        )

    def test_stale_project_keeps_its_saved_enabled_setting(self) -> None:
        project_table_rows(self.store)

        self.assertTrue(self.store.get("B-STALE").enabled)


if __name__ == "__main__":
    unittest.main()
