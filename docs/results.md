# Results in detail

HerdSight has not been flown on a real farm: everything here is public drone data or simulation, and each section says which. The scorecard and every number on this page are checked against `results/` by `scripts/check_readme_numbers.py`.

## Scorecard

I set seven targets before the main work began, made up of 15 separate checks (`configs/specs.yaml`). **One target of the seven is met, and 2 checks of the 15.** Two more haven't been measured yet.

![Scorecard: each check with its result, its 95% range and the band that passes. Only the simulated mission and the herd false-alarm check pass](figures/scorecard.svg)

<!-- scorecard:start -->
| Target | Measured on | Checks met | |
|---|---|---|---|
| Find cattle in a photo | held-back farm, scored once | 0 of 3 | Not met |
| Count each photo, with a range | held-back farm, scored once | 0 of 3 | Not met |
| Count a whole flight | 20 development flights, out of fold | 0 of 1 | Not met |
| Alert when animals are missing | 4,000 held-back simulated farms | 0 of 2 | Not met |
| Fly a full mission | simulation, automated test | 1 of 1 | Met |
| Farmers can use the dashboard | 5 non-technical testers | - | Not yet tested |
| Spot herds during the flight | held-back farm, scored once | 1 of 4 (1 not measured) | Not met |
<!-- scorecard:end -->

The held-back data was scored once: a farm from the public dataset never used for training or tuning, and simulated farms that had never been run. **The whole-flight count is the exception.** Its 20 flights come from the development farms, each predicted by models that hadn't seen that survey day, because the held-back farm has no checked flight totals.

Two cautions when reading the chart. The ranges on the held-back farm are very wide because it has only three survey days, and the herd false-alarm check is an easy one to pass, because that farm has no empty photos. HerdSight has not been flown on a real farm, so everything here is public data or simulation.

Most of the misses come back to one problem: on a farm it hasn't seen, the detector misses too many cattle. With perfect detections, the counting and alert steps get close to their targets. The sections below go through each result.

## Finding cattle in a photo (public data)

![The detector's marks on a close-up of a drone photo: 30 of 31 cows found](figures/photo_detections.jpg)

*What the detector sees, on the farm it had never seen before. Green and blue boxes are cows it found (IoU 0.5; blue means the box centre is slightly off). This part of the photo went well: 30 of 31 found.*

![Share of cattle found by the detector](figures/detector_recall.svg)

I trained and scored the detector on the public ICAERUS drone dataset: 1,323 photos and 3,392 cattle from three French farms. On Jalogny and Mauron it finds 77% of the cattle on survey days it didn't train on, and 58% when the whole farm is left out of training.

**Derval is the most interesting failure.** It has only one survey day, so no model that scores it has ever trained on it. The detector finds 21% of its cattle there (15% with the cross-validation models, which train on less data).

![A Derval photo, plain on the left and with the detector's marks on the right: cattle packed in tree shade, almost all missed](figures/photo_derval.jpg)

*The Derval photo with the most misses: black-and-white cows packed together in tree shade.*

Dark coats, shade and touching animals each lower the share found, and on Derval they come together. Cattle with none of the three are found 67% of the time, close to 74% on Jalogny and Mauron (IoU 0.5). But 57% of Derval's cattle have two or three of them, against 10% on the other farms, and those are found 25% of the time.

![Share of cattle found on Derval and the other farms, by how many of the three problems each animal has](figures/derval.svg)

I tested the light on its own: brightening the shadows and detecting again found fewer cattle (32% against 37%), and enlarging the photos found the same share with many more false marks. So it isn't simply exposure or size. Two training changes aimed at dark coats and tight groups did not beat the reference model on unseen farms either. With one survey day I can't go further than that.

**On empty ground it also sees cattle that aren't there:** 0.26 false marks per empty photo, and 0.46 on a farm left out of training. They pile up over a flight, and unevenly:

![False marks on photos with no cattle, added up for each of the 20 development flights](figures/empty_photo_marks.svg)

Most flights have few, but the worst has 88. When I reviewed the first detector's false marks they were mostly farmyard and pale objects, like the wrong marks on the held-back farm below.

## Learning a new farm from its own photos (public data)

![Share of cattle found and correct marks against the number of the farm's photos learned](figures/onboarding_curve.svg)

Because the detector struggles on farms it hasn't seen, the plan is to start each farm from the general model, teach it with labelled photos from that farm's first few surveys, and then check it on the farm's later surveys. I tried this on two public farms. On Jalogny, the share of cattle found went up from 68% with none of its photos to 76% with 168. On Mauron, which was scored in a different season, it went from 53% to 68% with 200 photos.

Both farms improved as the detector saw more of their photos, but neither reached the level I set before the runs (80% found and 80% of marks correct), so I can't claim it. Giving it all 447 of Mauron's photos didn't help any further (66% found). Past a couple of hundred photos from the same days, it stopped improving. My guess is that photos from more days and seasons would matter more than simply more photos, and that is the next thing I want to test. It's also only two farms and one random draw of photos, so I'd treat this as an early sign rather than a firm result.

## The final test on a farm held back from the start (public data)

Before any work began, I set one farm in the public data aside and never used it for training or tuning. At the end I froze the final models and settings and scored that farm once: 62 photos with 1,355 cattle. The final detector found 69% of the cattle, and 74% of what it marked were actually cattle. The target was 80% for both. That lands between how it did on farms it had trained on (77%) and on the same farms left out (58%), which is roughly what I expected. These count as misses, and I didn't rerun the test to try to improve them.

**Two matching rules.** The targets use a strict centre rule: a mark counts only if its centre lands within 9% of the cow's width of the labelled centre. I picked it at the start because it doesn't depend on which way a cow is facing. The usual rule for detectors is box overlap (IoU of at least 0.5), so here are the same marks under both:

![Recall and precision on the test farm under the centre rule and under IoU 0.5, with 95% ranges](figures/test_farm_rules.svg)

The targets were set on the centre rule before the test, so that target stays not met. The centre rule is strict even for people: when I labelled 94 cows a second time, about 1 in 10 of my own centres would have failed it.

**Where it goes wrong.** This is a post-test analysis: I went back through the stored marks, with nothing re-run and no target changed. My first diagnosis, made under the centre rule, blamed crowding. It treated a box drawn slightly off centre the same as a cow that was never seen. Separating the two with IoU changes the picture.

![Share of cattle found, found with the centre off, and missed, on and off grass and crowded or apart](figures/test_farm_misses.svg)

On grass, crowding mostly moves the box off centre (blue) and the cow is still found. The real misses (orange) are largely off grass, in the farmyard: 93% of cattle were found on grass and 51% off it. Crowding makes the farmyard worse.

![The detector's marks on a tightly packed herd on grass: 63 of 72 cows found](figures/photo_crowded.jpg)

*The photo that scored worst under the centre rule. Most of the cows that counted as missed have a box on them (blue).*

![The detector's marks on cattle in a farmyard pen: most are missed](figures/photo_farmyard.jpg)

*The photo with the most misses off grass: cattle in a pen, on dark mud with hard shadows.*

The wrong marks tell the same story. Two thirds of them (78 of 116) are nowhere near a cow, and all 78 are from the three flights that cover the farmyard:

![Eight wrong marks: roof vents, a stone, a tarpaulin, a trailer and white debris](figures/photo_wrong_marks.jpg)

*Every 11th of those 78 marks. The detector is picking out roof vents, stones and equipment.*

I split the photos by ground after seeing the errors, and those flights show the same yard again and again, so this is a lead and not a proven cause. Mud alone doesn't explain it: on Jalogny, where the cattle are mostly white, the detector finds 93% off grass. Pens, shadows and farm buildings are my next suspects, but I haven't tested them. Farmyard photos, with and without cattle, are the training data I would add first.

I had also tried showing the detector each photo mirrored and enlarged, checked on the training farms only. It didn't help with crowded cattle under either rule, so I left the detector as it was.

**Counting each photo.** The count was off by 2.2 animals per photo, against a target of 0.45. The target itself is part of the problem. I set it, and fitted the count ranges, on development photos that are mostly empty, and then applied both to a farm with no empty photos at all:

![Share of photos by number of cattle, development farms against the test farm](figures/photo_mix.svg)

An empty photo is easy to count. Even on the development farms, the error is 0.57 over all photos and 1.6 on the photos that have cattle in them. A target as a share of the herd, set on photos with cattle only, would have been a fairer test. The count ranges have the same weakness: they held the true count on 79% of photos (target 85% to 95%). I later tried ranges that widen with the count, on the training data only, but they came out too wide to be any use.

**Spotting herds.** The small onboard model, which is meant to spot herds during the flight, found 52% of the herds on this farm. In earlier tests it found 99%. I haven't broken those misses down in the same way yet.

## Counting a whole flight (public data)

![Whole-flight count error](figures/flight_count_error.svg)

Adding up every photo overcounts by about 250%, because the same animals show up in photo after photo. Matching animals between photos brings the error down to about 25%. My final method is no better than plain image alignment as far as these flights can tell: the gap between them is far smaller than the uncertainty. The target is 15%. With perfect detections the same method gets to 12.5%, so most of the remaining error comes from the detector.

![Counted against checked total for each of the 20 flights](figures/flight_counts.svg)

All eight Jalogny flights are inside the target. Every flight that misses has 35 cattle or fewer, on the other two farms. On 200 simulated flights held back for one test, the error was 28%.

**How far to trust the checked totals.** I checked every flight's total myself, starting from links between the dataset's labels. As a test, I counted five flights again blind, straight from the photos. My blind count was lower on four of the five and 28% different on average, which is as large as the error I'm measuring. In one flight it was below the number of cattle visible in a single photo, so that one was my miscount. In the others I can't say which count is right. So I treat the flight result as indicative, and a second person checking those flights is the next step.

## Deciding when to alert (simulation)

![Alert trade-off on 4,000 simulated farms](figures/s4_curve_validation.svg)

Every count comes with a range, and HerdSight only alerts when the whole range sits below the number of animals the camp should have. I tried several alert rules on 4,000 simulated farms with losses, animals moved between camps, and mistakes in the records, and measured how many false alarms each rule raised against how many real losses it caught. The chart shows each rule at each setting of the alert dial. The shaded box is the target.

With the final detector's counting error, none of the rules reaches the box. I then ran a separate set of 4,000 simulated farms once, kept aside for this test. The standard rule raised 1.6 false alarms per 100 surveys and caught 46% of losses of five or more animals. The target was at most 1.5 false alarms and at least 65% caught. If counting reached its own target, the same farms would give 1.2 false alarms and 64% caught, still just short. So improving the alerts mostly means improving the counts, rather than changing the rule.
