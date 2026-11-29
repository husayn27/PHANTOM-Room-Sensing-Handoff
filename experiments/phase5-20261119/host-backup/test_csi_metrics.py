import json
import unittest
from csi_metrics import Calibration, compare, decibels, spectrum
from live_csi import decode


class MetricsTests(unittest.TestCase):
    def test_common_gain_and_shape_are_distinct(self):
        ref = [10.] * 56
        result = compare([20.] * 56, decibels(ref))
        self.assertAlmostEqual(result['level_db'], 6.020599913)
        self.assertAlmostEqual(result['shape_db'], 0)
        result = compare([10.] * 28 + [20.] * 28, decibels(ref))
        self.assertGreater(result['shape_db'], 2)

    def test_guard_dc_and_lltf_excluded(self):
        data = [0] * 256
        data[0:4] = [127] * 4
        data[128:130] = [127,127]
        self.assertEqual(spectrum(data), [0.] * 56)
        for k in (-28, 28):
            data[2*(64+k%64)] = 3
            data[2*(64+k%64)+1] = 4
        self.assertEqual(spectrum(data)[0], 5)
        self.assertEqual(spectrum(data)[-1], 5)

    def test_calibration_change_and_dropout(self):
        cal = Calibration()
        cal.begin(0)
        for i in range(51):
            cal.add({'t':i*.2,'channel':11,'spectrum':[10.]*56})
        self.assertTrue(cal.state()['ready'])
        for i in range(51,57):
            result=cal.add({'t':i*.2,'channel':11,'spectrum':[10.]*28+[30.]*28})
        self.assertTrue(result['changed'])
        self.assertIsNone(cal.add({'t':20,'channel':11,'spectrum':[10.]*56}))
        self.assertFalse(cal.state()['ready'])

    def test_decoder_rejects_unsupported_layout(self):
        row={'mac':'1a:00:00:00:00:00','sig_mode':1,'bandwidth':0,'secondary_channel':0,'stbc':0,'len':256,'data':json.dumps([1]*256),'id':1,'local_timestamp':1,'rssi':-60,'channel':11,'first_word':1}
        self.assertEqual(len(decode(row)['spectrum']),56)
        row['len']=128
        with self.assertRaises(ValueError): decode(row)


if __name__ == '__main__':
    unittest.main()
