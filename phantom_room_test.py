"""Score recorded ESP32 CSI or run three operator-confirmed room trials."""
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from threading import Event

import numpy as np
import serial
from csi_packet import compact_row, decode
from csi_serial import open_no_reset
from phantom_hardware import CSI_HEADER
from public_csi.train import BINS, windows

ROOT = Path(__file__).resolve().parent


def score(lines, model, activity_model=None):
    times, amplitudes, spectra = [], [], []
    bins = model.get("iq_bins", BINS)
    rejected = 0
    for line in lines:
        if not line.startswith(('CSI_B64,', 'CSI_DATA,')):
            continue
        try:
            row = compact_row(line) if line.startswith('CSI_B64,') else dict(zip(CSI_HEADER, next(csv.reader([line])), strict=True))
            point = decode(row)
            iq = np.asarray(json.loads(row['data']))
            amplitudes.append(np.hypot(iq[2*bins], iq[2*bins+1]))
            if activity_model is not None:
                spectra.append(point['spectrum'])
            times.append((point['device_us'] % 2**32) / 1e6)
        except (ValueError, KeyError, TypeError, csv.Error):
            rejected += 1
    features = windows(times, amplitudes, centered=True)
    labels = []
    for f in features:
        x = np.clip((f-model['mu']) / model['sd'], -8, 8)
        i = np.argmax(np.tanh(x @ model['w'] + model['b']) @ model['v'] + model['c'])
        labels.append(str(model['classes'][i]))
    result = dict(valid_packets=len(times), rejected_packets=rejected, predictions=labels)
    if activity_model is not None:
        from phantom_activity_candidate import features, predict
        result['fine_predictions'] = predict(activity_model, features(times,spectra))
    return result


def record(port, path):
    port.reset_input_buffer()
    end = time.monotonic()+25
    with path.open('x') as raw:
        while time.monotonic()<end:
            line=port.readline(2048).decode('ascii',errors='replace').strip()
            if line.startswith(('CSI_B64,','CSI_DATA,')):
                raw.write(line+'\n')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay', type=Path)
    cli.add_argument('--port', default='/dev/cu.usbserial-0001')
    args=cli.parse_args()
    with np.load(ROOT/'public_csi/public-baseline/buet-1.npz',allow_pickle=False) as model:
        if args.replay:
            with args.replay.open() as f:
                print(json.dumps(score(f,model),indent=2))
            return
        folder=ROOT/'recordings'/'room-test'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        folder.mkdir(parents=True)
        print('Saving recordings and scores in', folder)
        summary=[]
        with open_no_reset(serial.Serial,args.port,Event(),lambda _:None,attempts=1) as port:
            port.baudrate=921600
            for label,action in [('empty','Leave the room empty'),('static','Sit still'),('moving','Walk across the space between the boards repeatedly')]:
                input(f'\n{action}. Press Return for a 15-second preparation period. ')
                time.sleep(15)
                print('Recording 25 seconds...',flush=True)
                raw=folder/(label+'.txt')
                record(port,raw)
                print('\aRecording finished.',flush=True)
                with raw.open() as f:
                    result=score(f,model)
                print('Predictions:',result['predictions'],'| Valid packets:',result['valid_packets'])
                if not result['predictions']:
                    raise SystemExit(f'No usable windows. Raw capture saved at {raw}.')
                confirmed=input(f'Did the whole interval match "{label}"? [y/N] ').strip().lower()=='y'
                result.update(planned=label,confirmed=confirmed)
                summary.append(result)
                (folder/'results.json').write_text(json.dumps(summary,indent=2))
        for r in summary:
            if r['confirmed']:
                print(f"{r['planned']}: {r['predictions'].count(r['planned'])}/{len(r['predictions'])} windows correct")


if __name__ == '__main__':
    main()
