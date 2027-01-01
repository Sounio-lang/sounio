"""Run directly with Python 3 from the repository root."""
from pathlib import Path
import unittest

from pireus_claim_promotion_contract import CLAIMS, REPO_ROOT, receipt_matches


class ReceiptIntegrity(unittest.TestCase):
    def test_exact_governance_transition_only(self):
        self.assertEqual(len(CLAIMS), 4)
        for name, (_, path, digest, *_) in CLAIMS.items():
            with self.subTest(name=name):
                data = (Path(REPO_ROOT) / path).read_bytes()
                self.assertTrue(receipt_matches(data, digest))
                self.assertFalse(receipt_matches(data + b"x", digest))
                self.assertFalse(receipt_matches(data.replace(
                    b"validated_by: none", b"validated_by: A6"), digest))
                self.assertFalse(receipt_matches(data, "0" * 64))


if __name__ == "__main__":
    unittest.main()
