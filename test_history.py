import unittest
import tempfile
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
import history


class TestHistory(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'history.json'
        patcher = patch.object(history, 'HISTORY_FILE', self.path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_empty(self):
        self.assertEqual(history.load_history(), [])

    def test_add(self):
        history.add_record(7, 0.9)
        record = history.load_history()[0]
        self.assertEqual(record['digit'], 7)
        self.assertEqual(record['confidence'], 0.9)
        from datetime import datetime
        datetime.strptime(record['timestamp'], '%Y-%m-%d %H:%M:%S')

    def test_order(self):
        history.add_record(3, 0.8)
        history.add_record(7, 0.9)
        self.assertEqual([r['digit'] for r in history.load_history()], [7, 3])

    def test_restart(self):
        history.add_record(4, 0.85)
        code = f'import history; history.HISTORY_FILE = {str(self.path)!r}; assert history.load_history()[0]["digit"] == 4'
        subprocess.run([sys.executable, '-c', code], cwd=Path(history.__file__).parent, check=True)

    def test_clear(self):
        history.add_record(0, 1)
        history.clear_history()
        history.clear_history()
        self.assertEqual(history.load_history(), [])

    def test_invalid_digit(self):
        for digit in (-1, 10, True, 2.5):
            with self.assertRaises(ValueError):
                history.add_record(digit, 0.9)

    def test_invalid_confidence(self):
        for value in (-0.1, 1.1, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                history.add_record(7, value)

    def test_corrupt_file(self):
        self.path.write_text('{broken', encoding='utf-8')
        with self.assertRaises(OSError):
            history.add_record(7, 0.9)
        self.assertEqual(self.path.read_text(), '{broken')

    def test_write_failure(self):
        history.add_record(2, 0.8)
        with patch.object(Path, 'replace', side_effect=OSError('Write failed')):
            with self.assertRaises(OSError):
                history.add_record(7, 0.9)
        self.assertEqual(len(history.load_history()), 1)
        self.assertEqual(history.load_history()[0]['digit'], 2)


if __name__ == '__main__':
    unittest.main()
