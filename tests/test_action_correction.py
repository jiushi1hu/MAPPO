import csv
from datetime import date
from pathlib import Path
import tempfile
import unittest

import numpy as np

from harl.envs.cascade_reservoir.data_loader import IDS, load_release_bounds
from harl.envs.cascade_reservoir.dispatch_kernel import dispatch_release


class ActionCorrectionTest(unittest.TestCase):
    def test_mapping_bounds_follow_dates_and_reservoir_names(self):
        days = [date(2000, 1, i) for i in (1, 2)]
        columns = [f'{name}_{bound}_m3s' for name in reversed(IDS) for bound in ('Qmax', 'Qmin')]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'bounds.csv'
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, ['date', *columns])
                writer.writeheader()
                for day in reversed(days):
                    row = {'date': day.isoformat()}
                    for i, name in enumerate(IDS):
                        row[f'{name}_Qmin_m3s'] = day.day + i
                        row[f'{name}_Qmax_m3s'] = day.day + i + 10
                    writer.writerow(row)
            bounds = load_release_bounds(path, days)
            np.testing.assert_array_equal(bounds[:, :, 0], np.arange(5) + np.array([[1], [2]]))
            np.testing.assert_array_equal(bounds[:, :, 1], bounds[:, :, 0]+10)
            with self.assertRaises(ValueError):
                load_release_bounds(path, days[:1])

    def test_collapsed_dispatch_retains_command_dependent_cost(self):
        # Fixed storage forces each outlet to pass exactly its incoming flow.
        storage = np.zeros((2, 5))
        external = np.zeros_like(storage)
        external[:, 0] = 20.
        actions = np.array([[0.] * 5, [1.] * 5])
        result = dispatch_release(storage, external, actions, storage, storage,
                                  np.full(5, 50.), 1., mapping_min=np.zeros(5),
                                  mapping_max=np.full(5, 10.))
        np.testing.assert_array_equal(result['target_release'], 10*actions)
        np.testing.assert_array_equal(result['release'], np.full_like(actions, 20.))
        np.testing.assert_array_equal(result['realized_action'], np.full_like(actions, 2.))
        np.testing.assert_allclose(result['correction_penalty'], -(2-actions-.03))
        np.testing.assert_array_equal(result['actions'], actions)
        self.assertTrue(result['action_violation'].all())

    def test_target_inside_physical_interval(self):
        storage = np.full((1, 5), 100.)
        result = dispatch_release(storage, np.zeros_like(storage), np.full_like(storage, .25),
                                  np.zeros_like(storage), 2*storage, np.full(5, 80.), 1.,
                                  mapping_min=np.full(5, 4.), mapping_max=np.full(5, 20.))
        np.testing.assert_allclose(result['release'], 8.)
        np.testing.assert_allclose(result['correction_penalty'], 0.)
        self.assertFalse(result['action_violation'].any())
