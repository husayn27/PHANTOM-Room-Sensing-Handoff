# Ph3 — Quantitative activity separability (train split, grouped-by-trial)

Probe: logistic regression on 23-d window signatures, grouped-by-trial CV AUC. Windows per class from 4 s / 2 s hop, mask >= 0.9.

| Comparison | AUC | Windows | Trials | Reading |
|---|---|---|---|---|
| Walking vs hand waving | 0.987 | [84, 64] | [5, 4] | separable |
| Walking vs fast walking | 0.646 | [84, 66] | [5, 3] | weak |
| Sitting vs standing | 0.737 | [83, 113] | [3, 4] | weak |
| One vs two walking | 0.316 | [84, 73] | [5, 2] | weak |
| One vs two standing | 0.525 | [113, 40] | [4, 2] | weak |
| Both static vs mixed | — | [40, 36] | [2, 1] | insufficient trials |
| Bending vs squatting | — | [37, 45] | [2, 2] | insufficient trials |
| Entering vs exiting | — | [5, 10] | [2, 2] | insufficient trials |
| Sit-to-stand vs stand-to-sit | — | [3, 1] | [2, 1] | insufficient trials |

Repeat consistency: within-class trial-signature corr 0.988 vs between-class 0.939 (margin 0.049).

Honest caveat: the probe measures separability of 23 hand-picked signature features, not of raw CSI; a high AUC is necessary-not-sufficient evidence that the activity is learnable.
