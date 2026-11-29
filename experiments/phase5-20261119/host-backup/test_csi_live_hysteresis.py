"""Tests for LiveClassifier hysteresis: uncertainty immediate, switches confirmed once."""
import unittest

import numpy as np

from csi_features import WITHIN_FEATURES
from csi_live_model import LiveClassifier
from test_presence import window_packets

CLASSES = ['EMPTY', 'PERSON_WALKING']


class ScriptedModel:
    classes_ = CLASSES

    def __init__(self, script):
        self.script = list(script)

    def predict_proba(self, x):
        return np.array([self.script.pop(0)])


def shifted(packets, dt):
    return [dict(p, t=p['t'] + dt) for p in packets]


def run(script):
    live = LiveClassifier({'model': ScriptedModel(script), 'classes': CLASSES,
                           'uses_reference': False, 'window_s': 4.0,
                           'feature_names': list(WITHIN_FEATURES)})
    return [live.update(shifted(window_packets(), float(i)), 4.0 + i) for i in range(len(script))]


class HysteresisTests(unittest.TestCase):
    def test_confident_switch_confirmed_once_uncertainty_immediate(self):
        results = run([[0.9, 0.1], [0.9, 0.1], [0.9, 0.1],      # EMPTY anchor
                       [0.1, 0.9],                              # mixed mean -> UNCERTAIN
                       [0.1, 0.9],                              # raw WALKING, challenger 1
                       [0.1, 0.9],                              # challenger 2 -> switch
                       [0.5, 0.5],                              # uncertainty immediate
                       [0.9, 0.1], [0.9, 0.1], [0.9, 0.1]])      # switch back after confirm
        labels = [r['label'] for r in results]
        self.assertEqual(labels, ['EMPTY', 'EMPTY', 'EMPTY',
                                  'UNCERTAIN', 'UNCERTAIN', 'PERSON_WALKING',
                                  'UNCERTAIN',
                                  'UNCERTAIN', 'UNCERTAIN', 'EMPTY'])
        self.assertEqual(results[4].get('transition_pending'), 'PERSON_WALKING')
        self.assertEqual(results[4]['smoothed_label_raw'], 'PERSON_WALKING')

    def test_flicker_never_displays_alternating_labels(self):
        results = run([[0.1, 0.9]] * 3 +                       # WALKING anchor
                      [[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]])
        labels = [r['label'] for r in results]
        self.assertEqual(labels[:3], ['PERSON_WALKING'] * 3)
        self.assertEqual(labels[3:], ['UNCERTAIN', 'UNCERTAIN', 'UNCERTAIN', 'PERSON_WALKING'])
        self.assertNotIn('EMPTY', labels)

    def test_clear_reference_resets_hysteresis(self):
        live = LiveClassifier({'model': ScriptedModel([[0.9, 0.1], [0.1, 0.9]]),
                               'classes': CLASSES, 'uses_reference': False, 'window_s': 4.0,
                               'feature_names': list(WITHIN_FEATURES)})
        self.assertEqual(live.update(shifted(window_packets(), 0.0), 4.0)['label'], 'EMPTY')
        live.clear_reference()
        self.assertEqual(live.update(shifted(window_packets(), 1.0), 5.0)['label'], 'PERSON_WALKING')


if __name__ == '__main__':
    unittest.main()
