"""Offline checks for verified release downloads."""
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fetch_release import download


class DownloadTests(unittest.TestCase):
    @patch("fetch_release.requests.get")
    def test_partial_or_wrong_data_never_replaces_cache(self, get):
        expected = hashlib.sha256(b"model").hexdigest()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model"
            path.write_bytes(b"old")
            response = get.return_value.__enter__.return_value
            response.iter_content.return_value = [b"bad"]
            with self.assertRaises(ValueError):
                download("https://example.org/model", path, expected)
            self.assertEqual(path.read_bytes(), b"old")
            self.assertEqual(list(path.parent.iterdir()), [path])
            response.iter_content.return_value = [b"mo", b"del"]
            download("https://example.org/model", path, expected)
            self.assertEqual(path.read_bytes(), b"model")
            get.reset_mock()
            download("https://example.org/model", path, expected)
            get.assert_not_called()
