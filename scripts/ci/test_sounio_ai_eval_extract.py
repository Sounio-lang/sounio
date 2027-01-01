import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "dev"))

from sounio_ai_eval import extract_candidate_source


class ExtractCandidateSourceTests(unittest.TestCase):
    def test_rust_fence_with_prose_extracts_only_body(self):
        inner = "//@ run-pass\nfn main() -> i32 { 0 }\n"
        text = f"Here is the implementation:\n\n```rust\n{inner}```\n\nThis should compile and run.\n"
        extracted, meta = extract_candidate_source(text)
        self.assertEqual(extracted, inner)
        self.assertTrue(meta["candidate_extracted_from_fence"])

    def test_sounio_and_bare_fences_still_extract_body(self):
        inner = "fn main() -> i32 { 42 }\n"
        for tag in ("sounio", "sio", ""):
            text = f"```" + f"{tag}\n{inner}```\n"
            extracted, _ = extract_candidate_source(text)
            self.assertEqual(extracted, inner)

    def test_study_block_without_fence_is_not_mutilated(self):
        source = (
            "//@ run-pass\n"
            "study {\n"
            "    hypothesis {\n"
            "        name: \"treatment_response\"\n"
            "    }\n"
            "    fn run_analysis() -> i64 with IO {\n"
            "        42\n"
            "    }\n"
            "}\n"
        )
        extracted, _ = extract_candidate_source(source)
        self.assertEqual(extracted, source)

    def test_plain_prose_prefix_before_code_is_still_stripped(self):
        body = "fn main() -> i32 { 7 }\n"
        text = "Here is the code for your request:\n" + body
        extracted, _ = extract_candidate_source(text)
        self.assertEqual(extracted, body)


if __name__ == "__main__":
    unittest.main()
