import os
import tempfile
import unittest

import flowio
import numpy as np

import csv_to_fcs


class CsvToFcsTests(unittest.TestCase):
    def test_converts_english_and_german_csv_without_changing_events(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, 'input')
            output_path = os.path.join(directory, 'output')
            os.mkdir(input_path)
            with open(os.path.join(input_path, 'english.csv'), 'w', encoding='utf-8') as file:
                file.write('A,B\n1.5,2.5\n3.5,4.5\n')
            with open(os.path.join(input_path, 'german.csv'), 'w', encoding='utf-8') as file:
                file.write('A;B\n1,5;2,5\n3,5;4,5\n')

            csv_to_fcs.convert_csv(input_path, output_path, [0, 1000])

            for filename in ('english.fcs', 'german.fcs'):
                with self.subTest(filename=filename):
                    data = flowio.FlowData(os.path.join(output_path, filename))
                    names = [data.text[f'p{index}n'] for index in range(1, data.channel_count + 1)]
                    events = np.asarray(data.events).reshape(data.event_count, data.channel_count)
                    self.assertEqual(names, ['A', 'B'])
                    np.testing.assert_allclose(events, [[1.5, 2.5], [3.5, 4.5]])

            summaries = [
                name for name in os.listdir(output_path)
                if name.startswith('csv_to_fcs_') and name.endswith('.txt')
            ]
            self.assertEqual(len(summaries), 1)
            with open(os.path.join(output_path, summaries[0]), encoding='utf-8') as summary:
                contents = summary.read()
            self.assertIn('Files converted: 2', contents)
            self.assertIn("'english.csv' -> 'english.fcs': events=2, channels=2", contents)
            self.assertIn("'german.csv' -> 'german.fcs': events=2, channels=2", contents)

    def test_rejects_csv_without_event_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, 'input')
            os.mkdir(input_path)
            with open(os.path.join(input_path, 'empty.csv'), 'w', encoding='utf-8') as file:
                file.write('A,B\n')

            with self.assertRaisesRegex(ValueError, 'contains no events'):
                csv_to_fcs.convert_csv(input_path, os.path.join(directory, 'output'), [0, 1000])


if __name__ == '__main__':
    unittest.main()
