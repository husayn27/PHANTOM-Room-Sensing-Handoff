import tempfile
from pathlib import Path
import unittest
import numpy as np

from phantom_five_research import (readiness,freeze,compare,channels,select_rows,
                                   WIDTHS,checked_split)


class FiveResearchTests(unittest.TestCase):
    def test_empty_real_dataset_blocks_metrics_and_training(self):
        with tempfile.TemporaryDirectory() as d:
            state=readiness(d)
            self.assertEqual(state["status"],"BLOCKED")
            self.assertIsNone(state["metrics"])
            self.assertFalse(state["trained"])
            with self.assertRaises(ValueError):freeze(d,Path(d)/"missing.json",Path(d)/"freeze.json")
            self.assertFalse((Path(d)/"freeze.json").exists())
            with self.assertRaises(ValueError):compare(Path(d)/"missing.json",Path(d)/"models")
            self.assertFalse((Path(d)/"models").exists())

    def test_normalization_is_fit_only_and_shapes_match_models(self):
        width=sum(WIDTHS.values())
        fit=[dict(valid=True,tensor=np.arange(width*20,dtype=np.float32).reshape(width,20))]
        transformed,mean,scale=select_rows(fit,["radar1"])
        held=[dict(valid=True,tensor=fit[0]["tensor"]+1000)]
        test,mean2,scale2=select_rows(held,["radar1"],mean,scale)
        self.assertEqual(transformed[0]["tensor"].shape,(8,20))
        self.assertEqual(transformed[0]["features"].shape,(24,))
        np.testing.assert_array_equal(mean,mean2)
        np.testing.assert_array_equal(scale,scale2)
        self.assertGreater(test[0]["tensor"].mean(),100)
        self.assertAlmostEqual(float(transformed[0]["tensor"].mean()),0,places=5)
        with self.assertRaises(ValueError):select_rows([dict(valid=False,tensor=None)],["csi1"])

    def test_actual_modalities_do_not_fabricate_missing_six_streams(self):
        self.assertEqual(sum(WIDTHS.values()),77)
        self.assertEqual(channels("light1",dict(adc_raw=123)),[123])
        self.assertEqual(channels("accelerometer1",dict(xyz_m_s2=[1,2,3])),[1,2,3])
        self.assertEqual(len(channels("csi1",dict(spectrum=[1]*56,rssi=-60))),57)

    def test_whole_sessions_and_shared_acquisition_overlap_guard(self):
        records=[dict(session_id=f"S{i}",room="R",participants=["P"],recording_id=f"R{i}",
                      source=f"/fixture/{i}",label="EMPTY",start_t=i*10,end_t=i*10+5,
                      acquisition_domain="clock") for i in range(5)]
        plan=dict(schema="phantom-grouped-split-v1",group_by=["session"],
                  train=["S0","S1"],validation=["S2"],calibration=["S3"],test=["S4"])
        self.assertEqual(len(checked_split(records,plan)["train"]),2)
        records[-1].update(start_t=0,end_t=5)
        with self.assertRaises(ValueError):checked_split(records,plan)
        records[-1].update(start_t=40,end_t=45)
        plan["group_by"]=["session","participant"]
        with self.assertRaises(ValueError):checked_split(records,plan)


if __name__=="__main__":unittest.main()
