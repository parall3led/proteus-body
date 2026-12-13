# A first physical body-change experiment

**Hod Lipson · robotics** chooses a bench-mounted, vertical two-link pendulum.
Give each lightweight link an encoder and a current-limited actuator. Fit a
captive, removable test mass at a measured radius on the distal link. The
question is whether a controller can recover the same small tracking motion
when the leg gets heavier. A fixed hip removes balance and foot slip as
competing explanations. This is a proposed experiment. It requires a matching
two-joint simulator and a fresh policy. The four-joint walking checkpoint
cannot drive it directly.

## Limits before motion

**Lipson · robotics** makes containment a prerequisite because even a disabled
pendulum can swing. Anchor the fixture, enclose the full swept volume and pinch
points, and fit mechanical stops outside the software travel limits. Keep
people outside the enclosure during motion. Provide a reachable, latching
hardware drive-power disconnect independent of the computer. Test the stop
and loss of communication before enabling loaded motion. Require manual rearm.

Record per-joint travel, speed, continuous current, torque, temperature,
payload and trial-duration limits from the selected components and fixture
review. Leave drives disabled until every bound and stop response is verified.
Start at the lowest usable power. A stale command, missing encoder, limit
violation or open guard must disable drive and latch a fault. Before touching
the rig, isolate power, prevent restart, support the links and verify stored
energy is controlled. See OSHA guidance on [guarding](https://www.osha.gov/etools/machine-guarding/introduction/general-requirements)
and [hazardous energy](https://www.osha.gov/control-hazardous-energy).
This plan still needs a rig-specific safety review.

## Three agreements between simulation and hardware

| Decision and role | Bench check |
| --- | --- |
| Torque · Sergey Levine | Calibrate signed command versus delivered joint torque, including saturation and slew. Apply the same measured caps in simulation. The simulated biped's 22 N·m default gives no hardware rating. |
| Timing · Levine | Hold each policy output for 20 ms (50 Hz). Measure sensor age, command latency and jitter, replay them in simulation and reject missed deadlines locally. |
| Contact · Francisco Varela | Keep the first pendulum clear of the ground in both settings. Before adding stance, measure tip compliance, damping and slip on a test surface. Validate predicted contact timing and forces on separate trials. |

**Maurice Merleau-Ponty · body schema** keeps the observation contract small.
Record timestamped angles, estimated angular velocities, requested and
applied commands. Hide the payload label from the controller so any estimate
has to come from movement. Use the existing D455 camera for an independent
tip trajectory check. Reserve the IMU and OpenVINS work for a moving base,
where pose drift becomes relevant.

**Levine · control** proposes testing NumPy inference on the Linux side of
the [Arduino UNO Q](https://docs.arduino.cc/hardware/uno-q/) and running
sampling, local command checks and a watchdog on its STM32. Reuse the UNO Q
MAVLink pipeline for timestamped telemetry. Benchmark the entire path under
logging load before trusting the cadence. The independent stop stays local.

## Progression and evidence

1. **Lipson · open loop.** Pulse one joint at a time within the reviewed
   limits. Verify signs, travel and current against logs. Fit inertia and
   damping, then check predictions on a different command sequence.
2. **Varela · feedback.** Track a slow reference using joint feedback.
   Repeat from matched starts with a fixed feedback controller. Establish
   tracking error, effort and fault counts before enabling any learner.
3. **Joshua Tenenbaum · identification.** Stop and isolate the rig between
   two equal trial blocks. Add the secured mass or perform a sham pause.
   Preserve the controller's estimate across the pause, then resume from the
   same pose. Compare a frozen controller with one updating a payload
   estimate from predicted versus measured acceleration. Alternate conditions
   across repeated trials and withhold at least one mass from calibration.

Measure time after restart to the first full cycle within the predeclared
nominal tracking-error band. Report failures separately, alongside effort,
estimated mass error and sham results. A paused intervention tests recovery
after restart. The uninterrupted halfway swap remains a simulation test.
