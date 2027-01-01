import unittest

from automotive_graphrag.drift_reduce_filter import clean_response_state, gap_remarks, has_content, strip_remarks


class StripRemarksTests(unittest.TestCase):
    def test_removes_remark_sentence_and_keeps_facts(self):
        text = "控制閥對地檢查符合規格後，應檢查間歇性故障。[Data: Sources (7909)] 提供的資料未說明 P2814 應監看哪個診斷項目。"
        cleaned, removed = strip_remarks(text)
        self.assertEqual(cleaned, "控制閥對地檢查符合規格後，應檢查間歇性故障。[Data: Sources (7909)]")
        self.assertEqual(removed, ["提供的資料未說明 P2814 應監看哪個診斷項目"])

    def test_citation_of_removed_sentence_is_removed_with_it(self):
        text = "應檢查間歇性故障。[Data: Sources (7909)] 資料未說明監看項目。[Data: Sources (7906)]\n輕搖線束。[Data: Sources (4588)]"
        cleaned, _removed = strip_remarks(text)
        self.assertEqual(cleaned, "應檢查間歇性故障。[Data: Sources (7909)] \n輕搖線束。[Data: Sources (4588)]")

    def test_paragraph_citation_stays_when_a_fact_before_it_stays(self):
        text = "應檢查間歇性故障並參照 GI-47。但提供的資料沒有說明如何搖動線束。 [Data: Sources (7909, 7913)]"
        cleaned, _removed = strip_remarks(text)
        self.assertEqual(cleaned, "應檢查間歇性故障並參照 GI-47。 [Data: Sources (7909, 7913)]")

    def test_removes_only_the_contrast_clause_after_a_fact(self):
        text = "若檢查結果正常，接下來應檢查間歇性故障，並參照 GI-47；但所提供的資料沒有列出如何振動線束。[Data: Sources (7863)]"
        cleaned, removed = strip_remarks(text)
        self.assertEqual(cleaned, "若檢查結果正常，接下來應檢查間歇性故障，並參照 GI-47。[Data: Sources (7863)]")
        self.assertEqual(len(removed), 1)

    def test_removes_comma_but_clause(self):
        cleaned, removed = strip_remarks("BCM 在 40 km/h 以上接收訊號，不過資料沒有提供更新頻率。")
        self.assertEqual(cleaned, "BCM 在 40 km/h 以上接收訊號。")
        self.assertEqual(len(removed), 1)

    def test_removes_contrast_clause_without_subject(self):
        text = "資料提到訊號檢查未通過時更換 BCM，但沒有說明更換後必須重新登錄 ID。"
        cleaned, removed = strip_remarks(text)
        self.assertEqual(cleaned, "資料提到訊號檢查未通過時更換 BCM。")
        self.assertEqual(len(removed), 1)

    def test_removes_english_remark(self):
        cleaned, removed = strip_remarks("The BCM receives the signal above 40 km/h. The data does not specify the update rate.")
        self.assertEqual(cleaned, "The BCM receives the signal above 40 km/h.")
        self.assertEqual(len(removed), 1)

    def test_keeps_facts_that_mention_inability(self):
        text = "一次只處理一個區段，而非同時搖動所有線束後無法判斷來源。若無法重現，則參照 Incident Simulation Tests。"
        self.assertEqual(strip_remarks(text), (text, []))

    def test_keeps_text_without_remarks_unchanged(self):
        text = "- 有各輪胎壓顯示：更換發射器或 BCM 後登錄。\n- 無各輪胎壓顯示：另含輪胎換位。"
        self.assertEqual(strip_remarks(text), (text, []))

    def test_heading_alone_is_not_content(self):
        self.assertFalse(has_content("# RE0F10E P2814 後續檢查\n\n"))
        self.assertTrue(has_content("控制閥對地檢查符合規格後應檢查間歇性故障"))


class GapRemarksTests(unittest.TestCase):
    def test_detects_gaps_that_the_narrow_filter_keeps(self):
        for text in (
            "資料只說要解除固定椅背飾件的 J 形扣，未說明底部、兩側與上緣各自的解除方式。[Data: Sources (6590)]",
            "資料沒有明說所有情況都必須在讀取自診結果前先登錄。[Data: Sources (8125)]",
            "ID 登錄未完成是故障碼的可能原因；資料未明文規定讀取自診結果前一律必須先登錄。[Data: Sources (8128)]",
        ):
            with self.subTest(text=text):
                self.assertEqual(strip_remarks(text)[1], [])
                self.assertEqual(len(gap_remarks(text)), 1)
                self.assertNotIn("Data:", gap_remarks(text)[0])

    def test_returns_the_narrow_filter_clauses_first(self):
        text = "應檢查間歇性故障；但資料沒有列出如何振動線束。"
        self.assertEqual(gap_remarks(text), strip_remarks(text)[1])

    def test_ignores_complete_answers(self):
        for text in (
            "單純斷接電瓶，資料未要求重新登錄。",
            "ECM 未提供訊號時，BCM 會記錄故障碼。",
            "依資料鎖緊螺栓。控制單元未記錄故障碼時結束檢查。",
        ):
            with self.subTest(text=text):
                self.assertEqual(gap_remarks(text), [])


class CleanResponseStateTests(unittest.TestCase):
    def state(self, *answers):
        return {"nodes": [{"id": index, "query": f"q{index}", "answer": answer} for index, answer in enumerate(answers)],
                "edges": []}

    def test_trims_and_drops_answers_in_place(self):
        state = self.state(
            "應檢查間歇性故障並參照 GI-47 的間歇性故障章節。資料未列出監看項目。",
            "提供的資料未說明 P2814 的下一步。",
            "輕搖相關線束與接頭，同時監看故障是否重現。",
            None,
        )
        report = clean_response_state(state)
        answers = [node["answer"] for node in state["nodes"]]
        self.assertEqual(answers, ["應檢查間歇性故障並參照 GI-47 的間歇性故障章節。", None,
                                   "輕搖相關線束與接頭，同時監看故障是否重現。", None])
        self.assertEqual(report, {"removed_clauses": 2, "dropped_ids": [1], "trimmed_ids": [0],
                                  "answers_before": 3, "answers_after": 2})

    def test_keeps_everything_when_every_answer_would_be_dropped(self):
        state = self.state("提供的資料未說明 P2814 的下一步。", "資料沒有列出監看項目。")
        report = clean_response_state(state)
        self.assertEqual([node["answer"] for node in state["nodes"]],
                         ["提供的資料未說明 P2814 的下一步。", "資料沒有列出監看項目。"])
        self.assertEqual(report["skipped"], "every answer would be dropped")

    def test_ignores_non_dict_state(self):
        self.assertEqual(clean_response_state("text"), {"removed_clauses": 0, "dropped_ids": [], "trimmed_ids": []})


if __name__ == "__main__":
    unittest.main()
