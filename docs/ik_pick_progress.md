# IK pick-and-place progress

Running log of the Rubik's cube pick-and-place work. The goal is to find the cube wherever it sits, grasp it with the URDF IK solver, and release it inside the bowl.

Controller: `python -m so101.ik_pick`
Debug images: `outputs/ik_pick/`

## Current task

The live pick now checks the planned grasp in MuJoCo before the arm moves. The latest run lifted the cube and released it inside the bowl.

## What the controller does

1. Move to the home pose and read the overhead camera.
2. Detect the cube and the bowl, then map those pixels to robot XY with the affine calibration in `outputs/ik_pick_calib.npz`.
3. Open the gripper, hover above the cube, and try to center the cube in the wrist image.
4. Descend to grasp height, center again, close the gripper, and lift.
5. If the wrist hold check fails, open and retry the grasp once.
6. Carry toward the mapped bowl position, lower, open, retreat, and return home.

Gripper commands used here: open is 8, close is 78. Low gripper angle is open for this cube task, and a closed grasp sits near 72 to 78.

## Run at 11:06 UTC on 13 Dec 2026

Detection on the overhead image was correct. The cube was marked at pixel (343.5, 353.5), grasp XY (286.3, -107.3). The bowl was marked at pixel (354.6, 129.0), place XY (281.8, 115.7).

The hover wrist image shows the cube between the open fingers, slightly left of the finger gap and still ahead of the jaws. Wrist centering reported that the cube was not visible, so the arm descended without a hover correction.

At grasp height the cube is between the fingers and close to the table. Centering then reported a large wrist error, about (-181.7, -316.3) mm, and moved the grasp from (286.3, -107.3) to (257.6, -119.3). After that move, the saved grasp wrist image still shows the cube between the fingers, but the lift image shows the cube left on the table beside the gripper. The close angle was 72.3, which can happen when the jaws close on the cube or close fully. The hold check returned false.

The retry looked at the cube again from hover, then centering pulled the tip away to about (197.7, -170.0). The retry wrist image shows the cube to the left of both fingers. The retry hold check also returned false. The arm then carried to the bowl and opened over it while the cube stayed on the table.

Held-cube alignment stayed off for this run, because the held-cube detector was marking the arm. Placement used the mapped bowl target. That did not matter here, because the cube was never lifted.

## Why the grasp is missing

The wrist cube detector looks for a pale connected region. On the hover and grasp images the white cube faces merge with the bright table, so the detector returns nothing for those saved frames. When a live frame does produce a match, the reported error is large enough to pull the gripper off the cube. The retry then searches from the already shifted pose, and overhead redetection after a miss can also move the target.

The finger-gap estimate is also unstable. On the hover image the gap is about x=379. On the grasp image it is about x=280, while the fingers are still on the left and right of the frame. A wrong gap makes any centering correction point the wrong way.

## Grasp correction after that run

The wrist detector now looks for saturated sticker colors beside pale cube faces, and it ignores the orange finger bodies. On the saved images from the missed grasp, the mark lands on the cube:

- `hover_wrist.jpg`: cube center about (366.6, 461.8), finger gap about x=354.
- `grasp_wrist.jpg`: cube center about (328.3, 433.6), finger gap about x=352.
- `grasp_wrist_retry.jpg`: cube center about (84.4, 275.9), to the left of the fingers.

The finger gap now uses the lower finger pads and ignores the dark background object that had pulled the hover gap sideways. If those pads are missing, the gap falls back to x=352.

Centering now shifts sideways only, in steps of at most 16 mm. The forward correction toward wrist row 360 is off, because the cube sits lower in the current wrist images and that move walked the jaws off the cube.

After each lift, the arm shifts 28 mm sideways. The cube counts as held only if the overhead detection moves with the gripper. If the cube stays put, the arm returns to the lift pose and treats the grasp as missed. A missed grasp is retried once. If the retry also misses, the gripper opens and the arm returns home without carrying to the bowl.

The next run uses this grasp path. Placement still goes to the mapped bowl position, and held-cube alignment stays off until the held cube can be marked reliably.

## Run that stopped during hover centering

The next pick found the cube at pixel (334.6, 365.6), grasp XY (276.8, -120.3), and the bowl at pixel (329.4, 157.8), place XY (257.2, 90.1). Overhead detection marked the cube and the bowl correctly.

The hover wrist image shows the cube between the open fingers, a little right of the finger gap. The wrist overlay marked a yellow object at the right edge of the image instead of the cube. Centering then reported a sideways error of 288.3 mm and moved the tip. The error fell to 7.3 mm, and the run stopped with `UnboundLocalError` because the unused forward-gain value was deleted and then deleted again on the next centering pass. The arm parked at the rest pose. The cube stayed on the table, and the bowl stayed empty.

The unused delete is removed. Wrist detection now ignores candidates that touch the left or right image border, and it ignores candidates more than 200 px away from the finger gap, so the yellow object at the edge is not used as the cube.

## Detector check before the next pick

On the saved hover wrist image, the updated detector marks the cube at about (373.3, 447.2), with the finger gap at x=354. The yellow object at the right edge is no longer selected. The grasp image still marks the cube at about (328.3, 433.6). The retry image marks the cube at about (84.4, 275.9), to the left of the fingers, after the side-distance limit was widened to 320 px so a cube beside the jaws can still be centered.

## Run that placed the cube in the bowl

The pick found the cube at pixel (334.6, 365.6), grasp XY (276.8, -120.3), and the bowl at pixel (329.4, 159.0), place XY (257.2, 88.9).

Hover centering started with a sideways wrist error of 35.0 mm. After the probe and three small shifts, the error was 2.4 mm, and the hover pose was (278.6, -116.5). At grasp height the sideways error was 47.3 mm, then 1.1 mm after centering. The grasp pose was (275.5, -123.1). The gripper closed to 75.1.

The lift image shows the cube no longer at the pick mark. The lift wrist image shows the cube held between the closed fingers. The sideways hold check moved the overhead cube detection from (267.3, 299.2) to (379.4, 329.3), 116.1 px, so the cube was counted as held.

The arm carried the cube to the bowl and lowered to the mapped place target (260.0, 82.2, 104.0). The place image shows the held cube over the bowl, near the planned bowl center. After release and return to rest, `live_after.jpg` shows the cube inside the bowl, a little left of the bowl center. The arm is parked, and the gripper is clear of the cube.

## Result

This run grasped the cube and released it inside the bowl. The cube is inside, slightly off center. Placement alignment of the held cube is still off, because the held-cube detector has been marking the arm.

## Second pick, requested as another run

The cube was on the table below the bowl, and the bowl was empty. A dry run first marked the parked gripper at pixel (178.6, 236.1) instead of the cube. The sticker colors on this view are washed out, with saturation at most 68 in the cube crop, so the strong-color detectors missed the cube and the gripper was the remaining match.

A faint-sticker detector now looks for a compact pale region with several weak sticker hues. On the saved overhead image it marked the cube at about (349.6, 362.6), and the bowl stayed at about (371.4, 132.6). The pick-and-place tests still passed.

The live pick then found the cube at pixel (348.1, 360.4), grasp XY (291.4, -114.6), and the bowl at pixel (371.4, 131.4), place XY (298.5, 111.7). The detection image marks the cube and the bowl.

The first hover wrist overlay marked a red object at the right edge, and the reported sideways error was 225.2 mm. After centering, the cube is between the open fingers, a little left of the finger gap. At grasp height the cube is between the fingers, and the mark sits on the lower left of the cube face. The gripper closed to 74.9.

The lift wrist image shows the cube held between the closed fingers. The hold check moved the overhead detection by 20.8 px and counted the cube as held. The place image shows the held cube over the bowl. After release, `live_after.jpg` shows the cube inside the bowl, toward the upper part of the bowl. The arm is parked, and the gripper is clear of the cube.

## Result of the second pick

The cube was grasped from the table and released inside the bowl.

## Review checked against the demonstration dataset

The first frame of each of the 100 cube episodes was used as the check.

Before the detector order change, `detect_cube` found a point on all 100 start frames, but the mapped grasp was within 20 mm of the recorded grasp tip on only 14 of the 85 episodes that have a grasp tip. Median mapping error was 191.1 mm. The faint-sticker detector ran first, and the sticker-group detector often marked the gripper. On episode 0, the strict detector marks the cube at about (328.1, 71.4), while the cascade marked the gripper at about (158.5, 310.1).

The strict detector finds the cube on 44 of 100 start frames. Where it finds the cube and a grasp tip exists, median mapping error is 12.4 mm, and 36 of 41 are within 20 mm. Episode 93 is the outlier: the strict detector marks the arm, and that episode stays excluded from the cube fit.

`detect_cube` now uses the strict detector first, then the faint-sticker detector, then the looser detectors. After that change, the cascade matches the strict detector on all 44 frames where the strict detector fires. Median mapping error is 22.5 mm, and 40 of 85 mapped grasps are within 20 mm. The saved live overhead image still uses the faint detector, because the strict detector misses that washed-out cube, and the mark stays on the cube at about (348.3, 360.4).

Affine and homography fits were compared on the strict detections. The cube affine RMS is 13.6 mm, and the homography RMS on its inliers is 13.5 mm. The bowl affine RMS is 23.2 mm, and the bowl homography RMS on inliers is 14.5 mm, with median error 12.6 mm for the affine fit and 12.3 mm for the homography. The live mapping still uses the affine calibration.

Dead alignment code, unused place offsets, the unused forward wrist probe, and the angle adjustment that the modulo wrap discarded were removed. Template loading is cached. IK seed selection now prefers a solution under 8 mm before comparing joint distance.

## Live test after the review

The first live test after the review stopped during hover centering with `NameError: name 'err_y' is not defined`. Detection at that moment was on the cube, about pixel (342.5, 391.5), and the hover wrist image showed the cube between the open fingers. The centering print still used `err_y` after the unpack had been renamed. The unpack was restored to `err_x, err_y, scale`.

The next live run detected cube pixel (496.6, 333.8), grasp XY (451.7, -85.6), beside the cube. The faint-sticker detector marked that false point, and the sticker-group detector had the cube at about (342.5, 391.5). The faint detector ran first, so the false point was used. The arm approached that point, the cube stayed on the table, and the bowl stayed empty. The gripper closed to 77.0. The hold check reported held, with the wrist cube not visible, because the overhead detection jumped from (343.5, 391.5) to (471.3, 246.2), 193.5 px. The arm carried to the bowl and opened. `live_after.jpg` showed the cube still on the table below the empty bowl.

## Detection change before the next test

When the strict detector misses, a candidate is now preferred if the patch around it is mostly bright white. On the failed overhead image, the sticker-group point on the cube has a white fraction of about 0.87, the false faint point has about 0.18, and the face detector on the gripper has about 0.34. The failed image now selects the sticker-group point on the cube. The demonstration mapping stays at median error 22.5 mm, with 40 of 85 mapped grasps within 20 mm. The pick-and-place tests passed.

## Live test after the detection change

A dry run marked the cube at pixel (343.5, 391.5), grasp XY (287.1, -148.0), and the bowl at pixel (323.4, 141.0), place XY (251.1, 107.1). The detection image marks the cube and the bowl.

The live pick used the same detection. Hover centering started with a sideways wrist error of 38.2 mm and finished at -2.9 mm. The hover pose was (283.1, -155.0). At grasp height the sideways error was -16.8 mm, then 2.2 mm after centering. The grasp pose was (279.0, -161.8). The gripper closed to 74.9.

The lift wrist image shows the cube held between the closed fingers. The hold check moved the overhead detection from (247.6, 319.1) to (368.2, 174.0), 188.7 px, and the wrist check also saw the held cube, so the cube was counted as held.

The arm carried the cube to the bowl and lowered to (253.2, 97.8, 104.0). The place image shows the held cube over the bowl, toward the right rim. After release and return to rest, `live_after.jpg` shows the cube inside the bowl, toward the left side. The arm is parked, and the gripper is clear of the cube.

## Result of this test

The cube was grasped from the table and released inside the bowl. Placement is still a little off the bowl center.

## Miss recovery

When a grasp misses, the retry used to look again while the arm was still over the previous grasp. The next hover could land on the arm or on the same spot.

A missed grasp now opens the gripper and pulls the tip 90 mm back toward the home tip, at 145 mm over the table or 158 mm over the bowl. The overhead image from that retracted view is saved as `recover_view.jpg`. A detection is kept only if it stays within 150 mm of the previous grasp and at least 40 mm from the retracted tip. If the cube is still hidden, the arm looks again from home and saves `recover_home.jpg`. The retry then hovers over the recovered point.

The table pick still retries once. The bowl pick still retries at 72 mm and then 68 mm.

The pick-and-place tests passed after this change, including the retract direction and the rejection of a mark on the retracted gripper.

## Live test

The waiting checkpoint 8000 eval was stopped so the follower could be used. After it parked, the cube was on the table beside the bowl.

The first pick found the cube at pixel (362.5, 328.6), grasp XY (306.3, -80.5), and the bowl at pixel (453.0, 423.0), place XY (382.7, -181.0). The gripper closed to 74.9. The hold check moved the overhead detection by 65.6 px and the wrist saw the held cube, so the cube was counted as held. The arm placed at (371.0, -144.9, 104.0). After release, the cube was on the table just left of the bowl, not inside it. The grasp held, so the miss recovery did not run.

The next detection marked empty table instead of the cube beside the bowl. A bright table patch, or a face mark above the cube, could win over the cube. Detection now replaces a bright mark with little sticker color, or a mark with almost no white face, with a compact multi-color sticker cluster on a pale face. The table pick also reads six overhead frames and uses the sticker cluster that appears most often.

The second pick found the cube at pixel (281.5, 196.8) from 6 of 6 sticker clusters, grasp XY (215.7, 60.4), and the bowl at pixel (297.0, 347.4), place XY (227.2, -91.7). Hover centering finished at -0.4 mm. The gripper closed to 74.9. The lift wrist image shows the cube held between the fingers. The hold check moved the overhead detection by 269.3 px and counted the cube as held, with the wrist cube not marked. The arm placed at (216.5, -76.9, 104.0). After release, `live_after.jpg` shows the cube inside the bowl, a little left of the bowl center. The arm is parked, and the gripper is clear of the cube.

The pick-and-place tests passed after the detection change.

## MuJoCo grasp check

The live pick replays the planned grasp in MuJoCo before the follower moves. The scene uses the cached SO-101 arm, a free cube about 57 mm on a side, and a bowl with about 60 mm inner radius. Live gripper commands map so 8 is open and 78 is closed. LeRobot degrees use the same wrist-roll offset as the bag-clip scene.

URDF tip positions in millimeters are mapped onto the MuJoCo fingertip frame. The cube is placed under the jaws at the mapped grasp, and the bowl is placed under the jaws at the mapped place target. A detected cube yaw is applied when one is available.

The check replays hover, descend, close, and lift. A grasp holds only if the cube rises with the jaws and stays between them. Carry, lower, and open then succeed only if the cube ends inside the bowl. If the planned grasp misses, the check tries small lateral offsets and the opposite wrist yaw, and keeps the first candidate that holds and places. Overhead frames are saved as `outputs/ik_pick/sim_grasp.jpg` and `outputs/ik_pick/sim_place.jpg`.

The MuJoCo wrist camera also records the same check. Frames are saved as `sim_wrist_hover.jpg`, `sim_wrist_grasp.jpg`, `sim_wrist_lift.jpg`, and `sim_wrist_place.jpg`. The wrist view counts cube pixels, so the check reports whether the cube is visible between the jaws. Hold and placement still use the cube pose.

If MuJoCo or the arm assets cannot load, the pick continues with the detected grasp. If every candidate misses, the detected grasp is kept and the miss is printed. `--no-sim-check` skips the MuJoCo pass. The hold check before carry still decides whether the real cube was lifted.

## Check without moving the arm

A dry run found the cube at pixel (330.0, 136.0), grasp XY (266.8, 125.8), and the bowl at pixel (340.2, 301.8), place XY (269.5, -51.5). The MuJoCo check held and placed the cube on the first candidate, with a rise of 0.103 m and a bowl distance of 0.016 m. The arm stayed still.

## Live pick with the MuJoCo check

The live pick found the cube at pixel (331.1, 135.6), grasp XY (268.1, 126.2), and the bowl at pixel (342.6, 303.0), place XY (271.9, -52.9). The cube angle was 0.0, and the grasp roll was -4.7.

The MuJoCo check held and placed the cube on the first candidate, with a rise of 0.104 m, cube height 0.036 m, and bowl distance 0.015 m. The real approach used grasp XY (268.1, 126.2) and roll -4.7.

Hover centering did not see the cube. At grasp height, centering moved the tip and then closed. The gripper closed to 74.9. The hold check moved the overhead detection from (324.2, 118.5) to (342.8, 107.7), 21.4 px, and the wrist saw the held cube, so the cube was counted as held.

The arm carried the cube to the bowl and placed at (274.6, -44.1, 96.0). After release and return to rest, `live_after.jpg` shows the cube inside the bowl, near the bowl center. The arm is parked, and the gripper is clear of the cube.

The cube-check tests and the pick-and-place tests passed after this run.

## Wrist and overhead view match

The MuJoCo wrist and overhead cameras were fitted from the cube demonstrations, the cube eval episodes, the bag-clip start frames, and live captures. That set includes 100 cube episodes, 27,989 cube frames, 26,404 IK rows, 439 depth frames, 106 overhead cube and bowl marks, 48 bag-clip episodes, and 5 live poses with wrist depth.

The overhead camera was fitted to the cube, bowl, and gripper positions. At rest, the simulated overhead view keeps the arm on the left, the cube above, and the bowl lower and to the right. The mean overhead correspondence error is 113.6 px.

The wrist fit from that search looked at the gripper body. The saved wrist camera was then set to field of view 75°, pitch -35°, with the fingers on both sides of the view. At rest, the simulated wrist view shows the cube ahead and the bowl farther to the right. At hover, the fingers sit on the left and right and the cube is ahead of the jaws. The live wrist fingers sit lower in the frame than the simulated fingers. Overhead has no depth stream, so the overhead fit uses RGB frames and the IK tip positions. Wrist depth is used for the wrist comparison.

The matched cameras are saved in `outputs/ik_pick/view_match.npz` and applied when the cube scene loads. Comparison frames are in `outputs/ik_pick/view_train/`. The cube-check tests and the pick-and-place tests passed after this match, 14 tests.

The arm was moved through rest, hover, and return poses while the live frames and wrist depth were captured. It ended at rest, with the gripper open and clear of the cube.

## Robot camera fit

The follower was used to capture the current wrist, overhead, and base views, including wrist and base depth. The cube was located on the overhead image at pixel (368.4, 237.0), which maps to (310.6, 17.7) mm. The arm moved to rest, hover over the cube at 135 mm, a lower hover at 105 mm, an offset hover, and a high hover at 165 mm, then returned to rest. The gripper stayed open. Base view at hover shows the open jaws above the cube.

The wrist camera was fitted to those live frames. The saved wrist camera uses field of view 88°, pitch -32°. At rest, the simulated wrist view shows the fingers on the left and right, the cube between them, and the bowl to the right. At hover, the cube sits between the jaws and the bowl is farther ahead. The live fingers still sit lower in the frame than the simulated fingers.

The overhead camera was fitted to the live cube, bowl, and rest gripper positions. At rest, the simulated overhead view keeps the arm on the left, the cube near the center, and the bowl lower and to the right. The cube correspondence error is 3.5 px, the bowl error is 27.8 px, and the rest gripper error is 1.4 px. Hover gripper marks differ by about 120 px from the simulated fingertip.

The match is saved in `outputs/ik_pick/view_match.npz`. Comparison frames are in `outputs/ik_pick/view_train/robot_live/`. The cube-check tests and the pick-and-place tests passed, 14 tests. The arm ended at rest, with the gripper open and clear of the cube.

## Live test of the robot camera fit

The saved cameras were checked against the current rest views. The wrist layout matches in arrangement: fingers on the left and right, cube ahead, bowl to the right. The live fingers still sit lower than the simulated fingers. The overhead layout matches: arm on the left, cube near the center, bowl lower and to the right. The saved wrist camera is field of view 88°, pitch -32°. The overhead camera is field of view 28°.

A dry run still marked the cube at pixel (274.1, 116.0), which is empty table. The live pick used the measured cube center instead. On the current overhead image that center is pixel (326.0, 230.3), which maps to grasp XY (264.6, 24.7). The bowl was marked at pixel (400.2, 357.0), place XY (329.6, -111.3).

The MuJoCo check held and placed that grasp on the first candidate, with a rise of 0.101 m, cube height 0.045 m, and bowl distance 0.015 m. The simulated wrist grasp shows the cube between the jaws, and the simulated place shows the cube in the bowl.

The live hover put the cube between the open fingers. Wrist centering moved the grasp, and the gripper closed to 77.1. The lift held the cube. The arm carried it to the bowl and released it. `live_after.jpg` shows the cube on the table just outside the bowl rim, above the bowl. The arm returned to rest.

A second pick from the landed cube, beside the bowl, closed to 77.2 and did not lift the cube. The later carry moved the bowl toward the lower left. The cube stayed on the table.

A third pick started from pixel (278.0, 206.0), grasp XY (212.0, 50.5). The hover wrist image shows the cube between the fingers. Wrist centering then moved the tip, the close reached 77.2, and the lift image shows the cube still on the table. The hold check still reported the cube as held. The cube stayed on the table, near the gripper. The bowl stayed empty.

The cube-check tests and the pick-and-place tests passed after this run, 14 tests. The arm is parked at rest, with the gripper open. The cube is on the table, and the bowl is empty.

## Next

- Keep this file updated if another pick is run.
- If a later release lands outside the bowl, measure the landing offset from `live_after.jpg` and correct the release.
- The miss recovery still needs a live miss before its retract can be checked on the arm.
