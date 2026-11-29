"""Deterministic six-stream SOFTWARE fixtures, never physical measurements."""
import argparse
import math
from pathlib import Path

import numpy as np

from phantom_fusion import create_profile
from phantom_recording import Recorder, example_config, write_new


def metadata(session, room, recording, activity="EMPTY", reference=False):
    return dict(session=session, room=room, recording=recording, activity=activity,
                count={"EMPTY": 0, "STANDING": 1, "WALKING": 1, "TWO_PEOPLE": 2}.get(activity),
                cohort="SOFTWARE-FIXTURE-NOT-HARDWARE", operator="offline-fixture",
                mode="SIMULATION", empty_reference=reference,
                notes="Generated software test input. No physical validity or accuracy implied.")


def packets(config, start_s, duration_s, activity, room=0, seed=1729, drop=None):
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2*math.pi, 6)
    state = np.zeros((3, 56))
    for step in range(round(duration_s*5)):
        for k, sensor in enumerate(config["sensors"]):
            if drop and drop(sensor["id"], step):
                continue
            t = step/5
            # Correlated noise, receiver-specific shape, common gain, activity modulation.
            level = .03*math.sin(.1*t+phases[k])
            amplitude = {"EMPTY": 0., "STANDING": .1, "WALKING": .9, "TWO_PEOPLE": 1.2}[activity]
            if sensor["kind"] == "csi":
                state[k] = .85*state[k] + rng.normal(0, .015, 56)
                shape = np.sin(np.arange(56)*.19+phases[k])
                modulation = amplitude*(1+.5*math.sin((1.8 if activity == "WALKING" else .2)*t))
                db = 25+room*.4+k*.2+level+state[k]+modulation*shape
                value = dict(spectrum=(10**(db/20)).tolist(), channel=11, rssi=-40-room)
            else:
                value = dict(presence=activity != "EMPTY",
                    motion=max(0., amplitude+.04*math.sin(t+phases[k])+rng.normal(0, .01)),
                    distance_m=max(0., (2.+room*.1 if activity != "EMPTY" else 0.)+rng.normal(0, .01)))
            # Fixed per-sensor latency, plus small bounded timing jitter. Same host clock.
            host_ns = round((start_s+t+.005*k+rng.uniform(0, .001))*1e9)
            yield dict(sensor=sensor["id"], identity=sensor["identity"], sequence=step,
                       host_ns=host_ns, device_us=round((t+1)*1e6),
                       clock_domain=config["clock_domain"], values=value)


def create(output, rooms=3, sessions_per_room=3, repeats=2, duration_s=8):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = example_config()
    write_new(output/"config.json", config)
    recordings, clock = [], 100.
    for room in range(rooms):
        room_id = f"room{room+1}"
        folder = output/f"{room_id}-empty-reference"
        ref = Recorder(folder, config, metadata(f"{room_id}-REF", room_id, "reference", reference=True))
        for p in packets(config, clock, 11, "EMPTY", room, seed=100+room):
            ref.ingest(p)
        ref.close()
        profile = output/f"{room_id}-profile.json"
        create_profile(folder, profile, "offline-fixture")
        clock += 20
        for session in range(sessions_per_room):
            sid = f"{room_id}-S{session+1:02}"
            for activity in ("EMPTY", "STANDING", "WALKING"):
                for repeat in range(repeats):
                    rid = f"{activity}-{repeat+1}"
                    folder = output/f"{sid}-{rid}"
                    recorder = Recorder(folder, config, metadata(sid, room_id, rid, activity))
                    for p in packets(config, clock, duration_s, activity, room,
                                     seed=1729+room*1000+session*100+repeat):
                        recorder.ingest(p)
                    recorder.close()
                    recordings.append(dict(path=str(folder.resolve()), profile=str(profile.resolve())))
                    clock += duration_s+2
    write_new(output/"index.json", dict(software_fixture_only=True, recordings=recordings))
    return output/"index.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(create(args.output))
