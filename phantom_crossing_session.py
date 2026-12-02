"""Record a timed two-link trial with host receive times and explicit cue times."""
import json
import time
from datetime import datetime
from pathlib import Path

# Keep an approach/preparation interval outside each scored observation.
STEPS = (
    ('Leave the monitored area', 12),
    ('Empty room', 45),
    ('Prepare to cross the table link', 8),
    ('Cross the table link once', 8),
    ('Prepare to cross the door link', 8),
    ('Cross the door link once', 8),
    ('Prepare to walk inside the triangle', 8),
    ('Walk inside the triangle', 15),
    ('Prepare to walk outside the triangle', 8),
    ('Walk outside the triangle', 15),
    ('Take a seat', 8),
    ('Sit still', 25),
    ('Stand up', 8),
    ('Stand still', 25),
    ('Leave the monitored area', 12),
    ('Empty room again', 45),
)


class CrossingSession:
    def __init__(self, root):
        self.root = Path(root)
        self.stream = None
        self.started = None
        self.folder = None
        self.moving = False

    def start(self, now, passive=False):
        if self.stream is not None:
            raise ValueError('A session is already recording')
        self.folder = self.root / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.folder.mkdir(parents=True)
        self.cues = (('Recording both links', 240),) if passive else STEPS
        manifest = dict(cues=self.cues, timing='host monotonic seconds relative to start',
                        labels='operator cues; actual compliance needs review',
                        started_unix=time.time())
        if passive:
            manifest.update(ground_truth=False,labels='Unlabeled engineering capture')
        (self.folder/'protocol.json').write_text(json.dumps(manifest, indent=2))
        self.stream = (self.folder/'frames.jsonl').open('x', buffering=1)
        self.started = now
        self.moving = False

    def state(self, now):
        if self.stream is None:
            return 'Ready' if self.folder is None else 'Recording closed'
        elapsed = now - self.started
        end = 0
        for cue, seconds in self.cues:
            end += seconds
            if elapsed < end:
                return f'{cue} · {end-elapsed:.0f} s'
        self.close()
        return 'Recording closed'

    def accept(self, receiver, line, now):
        if self.stream is not None:
            if now-self.started >= sum(seconds for _, seconds in self.cues):
                self.close()
            else:
                self.stream.write(json.dumps([round(now-self.started,6), receiver, line])+'\n')


    def mark(self, moving, now):
        if self.stream is None or now-self.started >= sum(t for _,t in self.cues):
            raise ValueError('Start a guided recording first')
        if type(moving) is not bool or moving == self.moving:
            raise ValueError('Expected the next motion transition')
        with (self.folder/'annotations.jsonl').open('a') as f:
            f.write(json.dumps([now-self.started,moving])+'\n')
        self.moving = moving

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
