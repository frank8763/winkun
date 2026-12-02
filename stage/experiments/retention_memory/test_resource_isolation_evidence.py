"""Zero-physics regression checks for preserving a transient overlap event."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from resource_isolation_evidence import PhysicalCoreOverlap, require_available


class IsolationEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='stage-isolation-test-', dir='/dev/shm')
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.collision = {
            'overlap': True,
            'stage_cpus': list(range(8, 16)),
            'other_compute_metadata': [{
                'pid': 987654, 'startticks': '123456',
                'threads': [{'tid': 987655, 'cpus': [24]}],
                'physical_overlap_cpus': [24],
            }],
            'phase_snapshot': {'overlap': False},
        }

    def test_transient_event_survives_without_rescan(self):
        scans = []
        def scan():
            scans.append(1)
            return copy.deepcopy(self.collision) if len(scans) == 1 else {'overlap': False}
        with self.assertRaises(PhysicalCoreOverlap) as caught:
            require_available(self.folder, context={'arm': 'F', 'task': 'fixture'}, snapshot_fn=scan)
        saved = json.loads(caught.exception.evidence_path.read_text())
        self.assertEqual(len(scans), 1)
        self.assertEqual(saved['snapshot'], self.collision)
        self.assertEqual(saved['context'], {'arm': 'F', 'task': 'fixture'})
        self.assertFalse(saved['other_processes_modified'])
        first = caught.exception.evidence_path.read_bytes()
        with self.assertRaises(PhysicalCoreOverlap):
            require_available(self.folder, snapshot_fn=lambda: self.collision)
        self.assertEqual(len(list(self.folder.glob('overlap_*.json'))), 2)
        self.assertEqual(caught.exception.evidence_path.read_bytes(), first)

    def test_no_overlap_passes_without_writing(self):
        clear = {'overlap': False}
        self.assertIs(require_available(self.folder, snapshot_fn=lambda: clear), clear)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_evidence_write_failure_still_stops_and_retains_snapshot(self):
        with self.assertRaises(PhysicalCoreOverlap) as caught:
            require_available(self.folder/'missing', snapshot_fn=lambda: self.collision)
        self.assertIsNone(caught.exception.evidence_path)
        self.assertIn('FileNotFoundError', caught.exception.evidence_error)
        self.assertEqual(caught.exception.event['snapshot'], self.collision)


if __name__ == '__main__':
    unittest.main()
