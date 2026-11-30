# The longer demo clips

These two short clips show what HerdSight does. They loop, so you can watch them again.

**Step 1: the drone surveys a camp.** This one is a simulation, but the drone is flown by the same autopilot software real drones use.

![Step 1: a simulated drone flies back and forth over a camp and takes 44 photos](figures/demo_1_survey.gif)

**Step 2: counting the cows in the photos.** This runs at home base after the flight. It uses two real photos from a survey flight over a French farm, from a public dataset.

![Step 2: two overlapping drone photos side by side, with yellow lines joining the cows HerdSight links between them](figures/demo_2_count.gif)

*This is a best case. Out of the hand-checked flights with 40 or more cattle, I show the one with the smallest count error (86 counted, 86 checked by hand). The average error is 25% ([results](results.md)). Even here, in these two photos, the matcher fails to link four repeats and counts them as new.*
