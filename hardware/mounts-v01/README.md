# Cal-EgoRig v0.1 mechanical mounts

Print **[one fit coupon](print/01-fit-coupon.stl)** first. It tests actual strap and tie hardware on a small part. The other three models are bench fixtures to verify sensor placement, geometry and cable routing. Use a headform, mock wrist and an unpowered dummy camera for the first assembly. Each STL contains one connected solid in millimetres, in its intended flat-bed orientation. The experimental bracket angles are relative to their mounting surfaces.

![Four mechanical mount meshes viewed in their print orientations](preview.svg)

| File | Envelope, mm | Feature and first use |
| --- | --- | --- |
| [01-fit-coupon.stl](print/01-fit-coupon.stl) | 38 × 30 × 3.2 | Looking at its broad face with long slots to the left, left-to-right openings measure 3.2 × 21, 3.8 × 21, 2.4 × 4 and 2.8 × 5 mm. The full parts use the larger strap and tie slots. |
| [02-head-camera-imu-25deg.stl](print/02-head-camera-imu-25deg.stl) | 92 × 38 × 21.45 | Centerline brow/headband wedge. The thick edge goes up on an upright headform. Nominal pitch is 25° down if the lens is normal to the sloped deck. Four slots surround each of two board regions. Both sensors share a single rigid deck. |
| [03-wrist-camera-15deg.stl](print/03-wrist-camera-15deg.stl) | 54 × 42 × 38 | Dorsal bracket with a near-vertical camera face leaning toward the fingertips. Its front normal points 15° below the distal direction when the base is horizontal. The same symmetric fixture can test either wrist. Cable exit may require a side-specific revision. |
| [04-fsr-bench-carrier.stl](print/04-fsr-bench-carrier.stl) | 46 × 28 × 4.7 | Flat FSR backing with an open tail path, 18.5 mm between rails and 1.5 mm rail height. Check the actual sensor outline and tail. Use an external compliant actuator for controlled bench tests. |

## Submit the first print at Jacobs

1. For academic work with current Berkeley affiliation, use [Jacobs Self-Service Printing → Start your Print Now](https://jacobsinstitute.berkeley.edu/jacobs-self-service-printing/). Follow its login link to the campus 3DPrinterOS workspace. The College of Engineering workgroup is **ENG**. If prompted after login, use **Dashboard → ⋮ → Add workgroup printers**.
2. Download the raw STL using GitHub's **Download raw file** action. In 3DPrinterOS upload only the coupon, units **mm**, one copy, 100% scale. Check the displayed envelope is **38 × 30 × 3.2 mm**. Keep its largest flat face on the build plate.
3. Select an available **Jacobs Ultimaker** and its campus PLA profile. Jacobs lists black/white PLA. White makes first-article marks easier to see. Use the lab defaults; if exposed, 0.2 mm layers and three walls are reasonable starting settings. Inspect the first layer and slot openings in the campus slicer. The coupon needs no supports. For the wrist bracket, inspect the small bridges over the tie slots before accepting the slice.
4. Review the estimated time and any charge shown, then send one print to the queue. Example job title: **Cal-EgoRig v01 strap fit coupon**. Note the job ID, printer/profile and completion email. The lab lists a 20-hour weekly limit absent specialist approval and asks for in-person collection within a week. Its page lists two different pickup entrances; follow the completion email.
5. Use your measured coupon before queuing the carrier. For a **staff-assisted** request, use the separate [JPS portal](https://jacobsinstitute.berkeley.edu/jps/), active registration and a valid Cal 1 Card. Select one machine per form. Zip only the chosen STL and job note together. A MakerPass is not required for JPS. Its academic/co-curricular scope, tiers and materials policy apply. For Fall 2026 the posted last JPS job submission date is **Dec 11**, and last pickup is **Dec 18**. Confirm live service and printer availability in the portal. [Term calendar](https://jacobsinstitute.berkeley.edu/hours-and-access/)

The [staff-assisted coupon ZIP](egorig-v01-coupon-jps.zip) already contains the STL and job note. To rebuild that ZIP from this directory:
```sh
zip -j egorig-v01-coupon-jps.zip print/01-fit-coupon.stl coupon-job.txt
```
Self-service takes the individual STL. Slicing and submitting from the campus account preserves the actual fleet profile, queue estimate and job receipt. A makerspace Prusa is an in-person backup for users with makerspace access. [Jacobs equipment](https://jacobsinstitute.berkeley.edu/our-spaces-at-a-glance/labs-and-equipment/)

## Assembly and first-article inspection

Bring calipers, nominal **20 mm** soft webbing, two narrow reusable ties per board, a nonconductive backing, the actual cable and foam/cardboard dummies cut to the board outlines. Record webbing width and thickness. These openings are provisional and a folded strap or sewn end may need a larger slot.

- **Coupon.** Measure length, width, thickness and the slot throats. Thread the bare strap end through each 21 mm slot, pull it back out and repeat five times. Check the narrow tie through the 2.8 × 5 opening. If the larger slot still binds, widen it in the design and regenerate before the full order. Record material, printer, dimensions and fit on the job note.
- **Brow.** Thread the strap through the two outer slots with the flat back against the headform. Place the mock camera on the left group as viewed on the print bed (slot-center spacing 20 × 26 mm projected into the base plane). Place the mock IMU on the right group (13 × 22 mm). Run each tie through a matched pair of slots around an insulated dummy or housing. Keep the lens, connector, IMU axes and cable clear. Place padding between the fixture and headform and restrain the cable separately on the strap. Square edges, tie heads and unverified retention make this a bench piece. A clip-on eyeglass frame requires its temple section and hinges to be measured first.
- **Wrist.** Place the broad base on the dorsal mock wrist. With the tall end leaning distally, fasten the camera dummy to the **distal** face using the two pairs of tie openings. Loop the soft strap through the base slots and route the cable proximally with a service loop. The lens must see the pinch point without blocking flexion. If visibility fails, log reach distance and viewing angle before changing pitch. To study a gripper, strap this fixture to a fixed mock gripper body only after measuring the strap path and sweeping both jaws. Derive a separate keyed gripper clamp from those dimensions.
- **FSR.** Place the film flat with the tail through the open end. Keep load off the rails and tail. Use the same soft actuator, backing and indexed preload for each run. Log baseline, repeated load and release, and drift. This exercise establishes mounting repeatability; absolute grip force needs an independent instrumented reference.

The mounts contain through slots for fixture straps, not a board-specific screw pattern. Record PCB length/width, hole centers from a datum, lens offset, connector keep-out including the installed plug, IMU breakout and strap section before the enclosure revision. Do not cinch bare components or put a rigid actuator directly against skin.

## Verification and editable source

[mesh-report.json](mesh-report.json) records checks on the serialized STL geometry. Every edge has two oppositely oriented incident triangles, every model is a single connected shell with positive signed volume and a Z=0 base. Cross-sections at 0.2 mm intervals offset from grid boundaries had closed contours. This is a geometric check. Campus slicing, real fit, wearing comfort, retention and optical calibration remain physical tests.

Regenerate using Node.js and its standard library:
```sh
node build.mjs
```
The [four-object 3MF](egorig-v01.3mf) is a millimetre-scale preview of all four fixtures. Open it in convert3d or a CAD/slicing application to inspect the individual objects. Use the single coupon STL for the initial print.

Edit the dimensions and angles inside `designRig()`. The generator writes the four STL files and the mesh report beside the source. [System architecture, reliability review and rollout gates](ARCHITECTURE.md)
