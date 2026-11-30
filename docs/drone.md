# The drone: mission, ROS 2 and PX4 (simulation)

Everything on this page is simulation.

The flying is done by ROS 2 nodes that talk to the PX4 autopilot, the open-source flight software many real drones run. Everything here is tested in Gazebo simulation, and the full mission runs as an automated test in GitHub Actions.

```mermaid
flowchart LR
    subgraph SIM[Gazebo simulation]
        CAM[Downward camera]
    end
    subgraph NODES[ROS 2 nodes]
        M["Mission node (C++)<br/>behaviour tree: arm, take off,<br/>survey, return, land"]
        CR["Camera-return node (Python)<br/>position from the camera<br/>when GPS fails"]
    end
    PX4[PX4 autopilot]
    HB[Home base<br/>counting]
    M -- position setpoints and commands --> PX4
    PX4 -- position and status --> M
    M -- each photo taken --> HB
    CAM -- live images --> CR
    PX4 -- attitude and GPS --> CR
    CR -- position from the camera --> PX4
```

- The **mission node** is written in C++. A behaviour tree (BehaviorTree.CPP) runs the flight one step at a time: wait until the drone is ready, arm, take off, survey, fly home and land. It steers the drone by streaming position targets to PX4. If the node ever crashes, PX4 notices the stream has stopped and flies the drone home on its own.
- The nodes share **custom ROS 2 messages and actions** (`ros2/herdsight_msgs`). Each photo is sent with the position PX4 itself estimated at that moment, never the simulator's true position, so home base works with the same information it would get on a real flight.
- The survey logic has its own C++ unit tests (GoogleTest).

**What the camera-return node sees.** If GPS fails during a flight, a drone no longer knows where it is and drifts with the wind. This node is HerdSight's answer. On the way out it saves snapshots of the ground. When GPS is lost, it matches each live camera image to those snapshots, works out where the drone is, and passes that position to PX4, which flies home. The clip below is one simulated test flight in a 5 m/s wind.

![The camera-return node after GPS is lost: the live camera image with matched features, and a map of the drone's position from the camera against its true path](figures/demo_3_gps_loss.gif)

## Returning home after GPS loss (simulation)

![Where the drone lands after losing GPS](figures/gps_loss_landing.svg)

When a drone loses GPS, the autopilot no longer knows where it is. It comes down "blind" and the wind carries it away. In simulation that put it about 200 m from where it took off in calm air, and 900 m away in a 5 m/s wind. To deal with this, HerdSight saves reference frames from its downward camera while GPS is still working. Once GPS is gone, it matches each new frame against those references, works out where it is, and hands that position to the autopilot so it can fly home.

The chart shows every valid test flight over six rounds of testing, and the clip above shows one of them from the node's point of view. For each round I wrote the pass rule down before flying. The camera return has landed within 0.3 m of its take-off point several times, in calm air and in a 5 m/s wind, but it isn't reliable yet: only 3 of 12 flights passed. In the last round, on a world it hadn't flown before, it passed in a 5 m/s wind and landed 0.3 m away. In calm air, oddly, it lost track of its position close to the ground, fell back to a blind descent, and landed 11 m away. In a 10 m/s wind it landed 0.2 m away, but its position errors on the way home went past the limits. The camera is fixed to the drone's body, so when the drone leans hard into the wind the camera sees the ground at an angle. I think a stabilised camera would fix most of this.

## Counting at night with a thermal camera (simulation)

![Simulated thermal frame at 40 m](figures/thermal_night_frame.png)

This is a simulated thermal camera at night. I added patches of warmer and cooler ground, some blur and sensor noise to make it less clean. At 40 m, counting the warm shapes gets within 5% of the true count, about 0.5 animals off per frame. Add rocks still warm from the day's sun and it overcounts by 8.9%, which is inside the 10% limit. The simulated cattle are just blocks at fixed temperatures, though. This shows the idea can work, but it tells me nothing yet about how it would do on real animals.

## The full mission and the farmer's dashboard

<p>
  <img src="figures/dashboard_farm.png" alt="Farm map: five camps need attention, coloured by status" width="300">
  <img src="figures/dashboard_camp.png" alt="Camp page: count, likely range, records and alert buttons" width="300">
</p>

The whole chain works in simulation. The drone plans and flies the survey in PX4 and Gazebo, the photos are counted at home base, and the result shows up on the dashboard. This runs as an automated test in GitHub Actions and passes. I also ran 16 overnight simulated missions over different worlds, and 16 of 16 passed all their checks.

The dashboard is built for a phone. The first line tells you whether any camp needs attention, with a coloured map of the camps and a list that puts the urgent ones first. Each camp shows its count, the likely range and what the records say, with a short plain-English message and big buttons for dealing with an alert. It copes with a weak signal too. The last results stay on the phone, and anything you tap is sent once the signal comes back. It's a first version and I haven't yet tested it with the five non-technical people I plan to. The screenshots use a made-up farm, and the page says so.
