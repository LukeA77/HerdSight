# G15: looking at each photo larger or mirrored to find crowded cattle (plan, written before the runs)

> Note added 2026-11-30 (D-60): the 54% and 82% below use the centre rule, which counts a box slightly
> off centre as a miss. Under IoU 0.5 the same predictions give 79% and 89%, and most of the remaining
> misses are off grass, so the statement that crowding is the largest single cause of missed cattle no
> longer holds. The plan is left as it was written. Recall of crowded cattle was recomputed under IoU
> for every candidate (`results/phase2/g15_crowding_iou.json`): none beats the normal pass, so the
> outcome (D-58) is unchanged.

## Why
On the held-back farm the final detector found 54% of cattle standing within one body length of another animal,
against 82% of cattle standing apart (`results/phase7/test_farm_failures.json`). Crowding is the largest single cause of
missed cattle. Training changes aimed at crowding have not helped on farms the model never saw: the G2 recipe
(copy-paste groups, repeats of tiles with touching animals, hard negatives; D-49), the G12 recipe (tight groups and dark
coats; D-50), a larger model (G4, H12) and oriented boxes (G7). G11 only made photos smaller. No run has yet looked at
photos larger than they were taken.

## What is run
Inference only: no model is trained, so this costs about two to four hours of free Kaggle GPU time
(`gpu/kaggle_g15.py`). The existing models predict every cross-validation photo out of fold three more ways
(`scripts/run_baseline.py --scale/--flip`): mirrored left to right at normal size (`f`), enlarged 1.5 times (`x15`) and
enlarged 1.25 times (`x125`). At 1.5 times, an average animal grows from about 35 to 53 pixels long, and two touching
animals are further apart in pixels.

Model sets: the reference models of the official cross-validation (`cv`, folds 0 to 2), and the leave-one-farm-out
reference models with seed 0 (`lofo`). Seed 1 (`lofo_s1`) is run only if a candidate passes stage 2.

## Candidates (fixed now)
| Candidate | Passes combined |
|---|---|
| F (stored as `FF`, because Windows folder names ignore case and `dfine_ref_F` would overwrite the mirrored pass `dfine_ref_f`) | normal + mirrored |
| X125 | enlarged 1.25 times |
| X15 | enlarged 1.5 times |
| MS | normal + enlarged 1.5 times |
| ALL | normal + mirrored + 1.25 times + 1.5 times |

Passes are combined by weighted box fusion (`scripts/g15_fuse.py`): boxes from different passes whose overlap
(intersection over union) is at least 0.55 are merged into one box, averaged by score, and the merged score is the sum of
scores divided by the number of passes, so a box that only one pass found keeps a low score. The normal pass is the
stored prediction of each model, already used in every earlier comparison.

## How a candidate is judged
Measures, scripts and rule are the ones every detector change has used, read from the frozen `configs/phase2.yaml`.
Each candidate gets its own operating threshold per fold, fitted on the other folds.
1. **Stage 1, official cross-validation** (`scripts/phase2_compare.py --candidate <c> --reference dfine_ref`, 1,323
   photos). The selection rule: better centre AP and better count error, both 95% intervals excluding zero, and no loss
   in worst-group recall. Recall of crowded and of apart cattle is reported for every candidate (`scripts/g15_report.py`)
   but is not part of the rule. If several candidates pass, the one with the highest centre AP goes on.
2. **Stage 2, farms the model never saw** (`scripts/phase2_lofo.py --prefix <c, lofo> --reference dfine_g6ref
   --reference-lofo`). The candidate must not lose on centre AP or count error. Different models make these predictions,
   so a candidate that passed stage 1 by chance among five is unlikely to pass again.
3. **Seed check.** As D-50 requires, a pass is repeated with the seed-1 leave-one-farm-out models before adoption.

Also recorded: seconds per photo for each candidate. Home base counts after the flight, so slower counting is acceptable
if it stays under the time the drone takes to fly the survey; this is noted, not a pass or fail.

## What it can and cannot claim
The held-back farm was scored once (D-54) and is not scored again; its numbers stay as the Phase 7 result. A candidate
that passes is adopted for home base on cross-validation and leave-one-farm-out evidence only, and its first clean test
is the next new data (S6 or the owner's own farm flights). Public data (ICAERUS), not a field result.

## If enlarging helps
If X15 or X125 passes stage 1 and raises the recall of crowded cattle, the follow-up (G16) trains the
leave-one-farm-out models on tiles enlarged by the same factor, so the model learns at that size instead of only being
shown it at test time. If no candidate passes, no further detector training is planned before new data arrives, and
the result is recorded as a decision.
