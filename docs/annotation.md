# Labelling and review

The public dataset came with upright boxes. Everything else needed labels or checks that did not exist, so each job got
a small review page, and I worked through them by hand. Each is a single HTML file that works offline, saves as you go and downloads its answers as
JSON, which a script then applies and scores.

![Four of the review pages: same animal, blind re-labelling, hard negatives, and oriented boxes](figures/annotation_tools.jpg)

| Job | What I did | What came out |
|---|---|---|
| Is it the same animal? (top left) | 1,092 questions over 20 flights: which pictures show the same cow, and which links are missing | The true count of each flight (`scripts/make_link_review.py`) |
| Blind re-labelling (top right) | Drew 94 random cows again without seeing the original boxes (6 skipped as unclear) | How much two careful labels differ, which sets the matching rule (`scripts/make_kappa_task.py`) |
| Hard negatives (bottom left) | Looked through 2,179 tiles where a model wrongly saw cattle | 4 turned out to have animals and were removed; the rest were used in training experiments, though the final model does without them (`scripts/mine_hard_negatives.py`) |
| Oriented boxes (bottom right) | Segment Anything outlined all 3,392 cattle; I checked 100 of the resulting rotated boxes | 99 good, 0 bad, 1 unsure (`scripts/make_sam_labels.py`) |
| Photos labelled empty | Checked 71 photos the dataset calls empty but the detector disagreed with | 3 do contain cattle and 3 are unclear; the published labels are still used for scoring (`scripts/make_empty_review.py`) |
| Blind flight count | Counted five flights again straight from the photos | Differed by 28% on average from the linked count, so flight results are called indicative (`scripts/make_blind_count.py`) |

## What I would do differently

- **A second person.** All of this is one person's judgement. The blind flight count is the clearest sign of why that matters.
- **Check the labels before the model.** Photos labelled empty that hold cattle, and flight links that join two different
  cows, were only found because a model or a clip disagreed with them.
- **Label the hard places first.** The farmyard photos turned out to matter most, and nothing in how I chose the training data looked for them.
