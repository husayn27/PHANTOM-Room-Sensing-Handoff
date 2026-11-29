import copy
import unittest
from csi_trial import PlacementTrial


def interval(trial, start, shape, level):
    trial.begin(start)
    result = None
    for i in range(117):
        result = trial.add({'t': start + i/5, 'comparison': {'shape_db': shape, 'level_db': level}}) or result
    return result


class TrialTests(unittest.TestCase):
    def test_signal_level_alone_can_separate_and_validation_is_frozen(self):
        trial=PlacementTrial()
        interval(trial,0,.3,0)
        interval(trial,24,.3,-6)
        model=copy.deepcopy(trial.model)
        self.assertIsNone(trial.error)
        for start,level in ((48,0),(72,-6),(96,0),(120,-6)):
            interval(trial,start,.3,level)
        self.assertEqual(model,trial.model)
        self.assertTrue(trial.report()['passed'])
        self.assertEqual(trial.report()['counts']['clear']['wrong'],0)
        self.assertEqual(trial.report()['counts']['clear']['valid_seconds'],30)
        self.assertEqual(trial.report()['counts']['clear']['missing_seconds'],0)
        self.assertTrue(all(i['correct'] == 15 for i in trial.report()['intervals']))
        self.assertAlmostEqual(trial.report()['intervals'][0]['feature_summary']['shape_db']['median_db'],.3)

    def test_pattern_feature_alone_can_separate(self):
        trial=PlacementTrial()
        interval(trial,0,.3,0)
        interval(trial,24,3,0)
        self.assertIsNone(trial.error)
        for start,shape in ((48,.3),(72,3),(96,.3),(120,3)):
            interval(trial,start,shape,0)
        self.assertTrue(trial.report()['passed'])

    def test_ambiguous_observation_is_uncertain(self):
        trial=PlacementTrial()
        interval(trial,0,.3,0)
        interval(trial,21,.3,-6)
        result=trial.predict([.3,-3])
        self.assertEqual(result['label'],'uncertain')

    def test_overlap_refuses_training(self):
        trial=PlacementTrial()
        interval(trial,0,.3,0)
        interval(trial,24,.35,.1)
        self.assertIn('overlap',trial.error)
        with self.assertRaises(ValueError):trial.begin(42)

    def test_validation_failure_cannot_pass(self):
        trial=PlacementTrial()
        interval(trial,0,.3,0)
        interval(trial,24,3,-4)
        for start in (48,72,96,120):interval(trial,start,.3,0)
        self.assertTrue(trial.report()['complete'])
        self.assertFalse(trial.report()['passed'])
        self.assertGreater(trial.report()['counts']['objects']['wrong'],0)
        self.assertEqual(trial.report()['false_alarms'],0)
        self.assertEqual(trial.report()['misses'],30)
        self.assertTrue(all(i['valid_seconds'] == 15 for i in trial.report()['intervals']))

    def test_false_alarms_and_misses_use_expected_held_out_labels(self):
        trial=PlacementTrial()
        interval(trial,0,.3,0)
        interval(trial,24,.3,-6)
        for start,level in ((48,-6),(72,0),(96,-6),(120,0)):
            interval(trial,start,.3,level)
        report=trial.report()
        self.assertFalse(report['passed'])
        self.assertEqual(report['false_alarms'],30)
        self.assertEqual(report['misses'],30)
        self.assertEqual(report['counts']['clear']['wrong'],30)
        self.assertEqual(report['counts']['objects']['wrong'],30)

    def test_under_sampled_seconds_are_missing_not_predictions(self):
        trial=PlacementTrial()
        interval(trial,0,.3,0)
        interval(trial,24,3,-4)
        start=48
        trial.begin(start)
        for second in range(15):
            trial.add({'t':start + 8 + second + .1,
                       'comparison':{'shape_db':.3,'level_db':0}})
        result=trial.add({'t':start + 23.1,'comparison':{'shape_db':.3,'level_db':0}})
        saved=result['interval']
        self.assertEqual(saved['valid_seconds'],0)
        self.assertEqual(saved['missing_seconds'],15)
        self.assertFalse(saved['sufficient'])
        self.assertFalse(trial.report()['complete'])
        self.assertEqual(trial.report()['counts']['clear']['correct'],0)
        self.assertEqual(trial.report()['counts']['clear']['missing_seconds'],15)

    def test_reference_loss_discards_model(self):
        trial=PlacementTrial()
        interval(trial,0,.3,0)
        interval(trial,24,3,-4)
        result=trial.add({'t':48,'comparison':None})
        self.assertEqual(result['event'],'trial_interrupted')
        self.assertEqual(result['completed_intervals'],2)
        self.assertTrue(result['model_frozen'])
        self.assertIsNone(trial.model)
        self.assertIsNotNone(trial.error)

    def test_interruption_counts_unscored_seconds_as_missing(self):
        trial=PlacementTrial()
        interval(trial,0,.3,0)
        interval(trial,24,3,-4)
        trial.begin(48)
        for second in range(4):
            for packet in range(3):
                trial.add({'t':56 + second + packet/10,
                           'comparison':{'shape_db':.3,'level_db':0}})
        result=trial.interrupt('Device counter reset.',60)
        self.assertEqual(result['active_interval']['valid_seconds'],4)
        self.assertEqual(result['active_interval']['missing_seconds'],11)
        self.assertIsNone(trial.active)
        self.assertIsNone(trial.model)

    def test_out_of_distribution_abstains(self):
        trial=PlacementTrial()
        interval(trial,0,.3,0)
        interval(trial,24,3,-4)
        self.assertEqual(trial.predict([30,30])['label'],'uncertain')


if __name__=='__main__':unittest.main()
