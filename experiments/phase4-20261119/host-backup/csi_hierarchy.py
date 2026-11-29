"""Random Forest hierarchy: presence -> any motion -> conditional one/two occupancy."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier

CLASSES = ('EMPTY', 'PERSON_STANDING', 'PERSON_WALKING', 'TWO_PEOPLE')


class HierarchicalRF:
    def __init__(self, config, n_jobs=-1):
        self.config = config
        self._n_jobs = n_jobs
        self.stages = {}

    @property
    def n_jobs(self):
        return self._n_jobs

    @n_jobs.setter
    def n_jobs(self, value):
        self._n_jobs = value
        for stage in self.stages.values():
            stage.n_jobs = value

    def fit(self, x, labels, moving):
        y, motion = np.asarray(labels), np.asarray(moving, dtype=bool)
        occupied, two = y != 'EMPTY', y == 'TWO_PEOPLE'
        masks = {'presence': np.ones(len(y), dtype=bool), 'motion': occupied,
                 'count_still': occupied & ~motion, 'count_moving': occupied & motion}
        targets = {'presence': occupied, 'motion': motion, 'count_still': two, 'count_moving': two}
        for name, mask in masks.items():
            if not mask.any():
                raise ValueError(f'Hierarchy needs labeled examples for stage {name}')
            forest = RandomForestClassifier(n_estimators=300, max_depth=self.config['max_depth'],
                                            min_samples_leaf=self.config['min_samples_leaf'],
                                            max_features=self.config['max_features'],
                                            class_weight='balanced_subsample', random_state=0, n_jobs=self.n_jobs)
            self.stages[name] = forest.fit(x[mask], targets[name][mask])
        self.classes_ = np.array(CLASSES)
        self.n_features_in_ = x.shape[1]
        self.feature_importances_ = np.mean([s.feature_importances_ for s in self.stages.values()], axis=0)
        return self

    def _positive(self, name, x):
        stage = self.stages[name]
        indices = np.flatnonzero(stage.classes_ == True)
        return stage.predict_proba(x)[:, indices[0]] if len(indices) else np.zeros(len(x))

    def predict_proba(self, x):
        present = self._positive('presence', x)
        moving = self._positive('motion', x)
        two_still, two_moving = self._positive('count_still', x), self._positive('count_moving', x)
        return np.column_stack((1 - present, present * (1 - moving) * (1 - two_still),
                                present * moving * (1 - two_moving),
                                present * ((1 - moving) * two_still + moving * two_moving)))

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]


def motion_labels(rows):
    out = []
    for row in rows:
        if row['label'] == 'TWO_PEOPLE':
            scenario = row.get('scenario')
            if scenario not in ('BOTH_STANDING', 'ONE_WALKING', 'BOTH_WALKING'):
                raise ValueError('Hierarchy requires TWO_PEOPLE activity-combination labels')
            out.append(scenario != 'BOTH_STANDING')
        else:
            out.append(row['label'] == 'PERSON_WALKING')
    return out
