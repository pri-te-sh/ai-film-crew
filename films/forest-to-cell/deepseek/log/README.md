# DeepSeek version: running log
Kept by Claude, the coordinator, while the film was being made. Failures stay in. Times are US Eastern, 24 December 2026.
Numbers per turn: [`stats.csv`](stats.csv). Pictures: [`stills/`](stills/), shrunk from the originals.

## Setup

- Model: DeepSeek 4.1 Flash (`deepseek-v4.1-flash:1214-cloud`) through Ollama cloud, 1M context, thinking on high.
- Driven with the DeepSeek Harness command line, web tools off. Two long-lived threads: camera and forest, leaf and cell. Same threads every round, so the cache is reused.
- Roles: DeepSeek writes all scene code. Claude writes the brief, runs the renders, looks at the pictures and sends notes. The person behind the project judges.
- Rendering: Blender 5.2.3, Cycles, one Colab G4 (RTX PRO 6000).
- DeepSeek may not open the other two films' folders. Checked from the tool calls of all 47 turns: it never did.

## Head start, so not a level race

The brief already held what the first two films taught us: the pacing measured from the reference (distance at each second), brightness and colour targets for ten distances, denoise settings that avoid grain, how to avoid pops, one job per message, numeric targets. The first two films had to find these.

## Rounds

### Forest 1 (24 Dec, 12:11 PM EST): camera path and a fir branch

- Result: code ran on the G4 first time, under 1 s a still. Pacing keys within 3%.
- Failed: the branch looked like a thorn bush, about 8 times too few needles ([`round1-branch.jpg`](stills/round1-branch.jpg)).
- Failed: camera ended below the leaf looking up, and dropped to the ground too early. Partly the reviewer's fault: "40 to 50 degrees above horizontal" can be read both ways. DeepSeek's own checks all passed, because it checked what the words said.
- Notes sent: needle spacing, size and layout in millimetres; a table of camera height and tilt for each distance.

### Forest 2 (12:27 PM): same two, fixed

- Worked: believable fir ([`round2-branch.jpg`](stills/round2-branch.jpg), [`round2-branch-backlit.jpg`](stills/round2-branch-backlit.jpg)), 33,000 needles, 71 to 73% cover. Camera hits every angle in the table exactly. Both approved after one round of notes.
- Failed: the light version for distant trees looks like a broadleaf hedge ([`round2-branch-light-version-fail.jpg`](stills/round2-branch-light-version-fail.jpg)).

### Leaf and cell 1 (12:11 PM): failed turn, then a restart

- Failed: it planned for 3 minutes, hit the 32,768-token reply limit and wrote no file. Fix: a higher limit, "write files early" in the brief, and the job split file by file.
- Second try (12:14 PM, 21 minutes): 2,161 cells, 108,000 chloroplasts, ran on the G4 first time, 2.6 to 5.6 s a still at 1280x720. Colours near target straight away (cell 20 um: mean 47/56/29 against 51/60/27).
- Failed: cell walls almost invisible, so the leaf reads as gravel ([`round1-leaf-1500um.jpg`](stills/round1-leaf-1500um.jpg), [`round1-leaf-400um.jpg`](stills/round1-leaf-400um.jpg)); chloroplasts like olives, nucleus like a marble or an eye, strands as pairs of hard white lines ([`round1-cell-120um.jpg`](stills/round1-cell-120um.jpg), [`round1-cell-20um.jpg`](stills/round1-cell-20um.jpg)).
- Notes sent: nine points with sizes, contrast and a wall-visibility check.

### Forest 3 (12:36 PM): whole trees in three levels of detail

### Leaf and cell 2 (12:38 PM): walls, softer shapes, movement

## Assessment so far (24 Dec, 12:45 PM EST)

- Good: takes correction well, clean code, all three G4 jobs ran without a crash, cell colours early.
- Weak: builds what the words say without judging how it looks, needs exact numbers.
- Open question: the full forest scene, the hardest part for Gemini and Claude too. Nothing of it exists yet.

## G4 time

| Job | Stills | Time |
|---|---|---|
| forest 1 | 4 | about 7 s |
| forest 2 | 4 | 0.7 to 1 s a still, plus about 1 s to build each branch |
| leaf and cell 1 | 5 | 76 s, of which 57 s is building the scene |

## Later rounds

### Forest 3 results: whole trees

- Failed: first crash on the G4, a missing import that a compile check cannot see. DeepSeek fixed it in 26 seconds. A stricter check (pyflakes) now runs before every upload.
- Worked: near trees read as spruces straight away ([`forest3-near-and-mid.jpg`](stills/forest3-near-and-mid.jpg)).
- Failed: far trees looked like clipped garden cypresses and some floated in the air ([`forest3-far-tree-fail.jpg`](stills/forest3-far-tree-fail.jpg), [`forest3-far-group-fail.jpg`](stills/forest3-far-group-fail.jpg)); trunk a smooth pipe with no bark ([`forest3-trunk-fail.jpg`](stills/forest3-trunk-fail.jpg)). All of DeepSeek's own number checks had passed. Partly the reviewer's fault: a limit of 5,000 triangles was too tight.

### Leaf and cell 2 results

- Worked: the honeycomb. Wall-visibility check went from not readable to 94% and 100% of cells passing ([`round2-leaf-1500um.jpg`](stills/round2-leaf-1500um.jpg), [`round2-leaf-400um.jpg`](stills/round2-leaf-400um.jpg), [`round2-cell-120um.jpg`](stills/round2-cell-120um.jpg)). 1.7 s a frame at 1080p.
- Failed: close up it still looks like a diagram: jagged strands, dark beans for chloroplasts, an egg for a nucleus ([`round2-cell-40um.jpg`](stills/round2-cell-40um.jpg), [`round2-cell-20um.jpg`](stills/round2-cell-20um.jpg)).

### Third worker started (12:50 PM): moss, dew and the log top

### Forest 4 results: trees again (21 minutes)

- Worked: near, middle and far versions now share one skeleton and the far tree matches the middle one ([`forest4-near-mid-far.jpg`](stills/forest4-near-mid-far.jpg)). First view inside a wood ([`forest4-wood-inside.jpg`](stills/forest4-wood-inside.jpg)), 2.5 s a still with 85 trees.
- Failed: crowns too narrow, bark blocky ([`forest4-bark-fail.jpg`](stills/forest4-bark-fail.jpg)), roots like tentacles ([`forest4-roots-fail.jpg`](stills/forest4-roots-fail.jpg)), some crowns still seem to float ([`forest4-far-group.jpg`](stills/forest4-far-group.jpg)), probably the camera's clipping distance. DeepSeek reported the floating as fixed because its own check measured something else.
- Its local tests used two full cores of the laptop and made the fan spin up; now run at low priority.

### Forest 5 (1:15 PM): tree fixes and the opening valley

### Moss 1 results (27 minutes): moss, dew, log top

- Worked: the best first try so far. At 18 cm the moss reads as a tiny conifer forest, the idea of the film ([`moss1-18cm.jpg`](stills/moss1-18cm.jpg), [`moss1-6cm.jpg`](stills/moss1-6cm.jpg)). 13,900 instances, 29 million triangles, ran first time, 54 s for 8 stills including the build.
- Failed: the leaf the film lands on sits in a dark pit, is cut off and half in shadow ([`moss1-hero-leaf-fail.jpg`](stills/moss1-hero-leaf-fail.jpg)); far too dark (medians 4 to 17% against 18 to 31%); placeholder background looks like bunting ([`moss1-1m-background-fail.jpg`](stills/moss1-1m-background-fail.jpg)).

### Leaf and cell 3 results (30 minutes)

- Worked: the cell came alive: fresh colour, glow, depth, soft background ([`round3-cell-70um.jpg`](stills/round3-cell-70um.jpg), [`round3-cell-40um.jpg`](stills/round3-cell-40um.jpg)).
- Failed: chloroplasts like glass sweets, nucleus like a grey coin ([`round3-cell-20um.jpg`](stills/round3-cell-20um.jpg)), and the leaf stage is olive while the cell stage is bright green, which would show as a jump ([`round3-leaf-400um.jpg`](stills/round3-leaf-400um.jpg)).

### Forest 5 results: crowns and the opening valley (11 minutes, then a 2 minute fix)

- Worked: tree crowns approved ([`forest5-trees-ok.jpg`](stills/forest5-trees-ok.jpg)). First valley is a believable place: 114,000 trees, layered ridges, mist, a stream ([`forest5-first-valley.jpg`](stills/forest5-first-valley.jpg)).
- Failed: second crash (a node passed where a socket was needed), fixed in 2 minutes. Each valley frame took 157 s with the GPU idle, because the mist made every needle a light source. The reviewer found the cause; DeepSeek had not flagged it.
- Failed: no green and no sunlight, mist too even; bark now looks like cobblestones ([`forest5-bark-cobblestones-fail.jpg`](stills/forest5-bark-cobblestones-fail.jpg)).

### Moss 2 results (11 minutes)

- Worked: close moss from 6 cm to 12 mm is bright and layered, with a clear hero leaf ([`moss2-3cm-ok.jpg`](stills/moss2-3cm-ok.jpg)).
- Failed: from 1 m the log is a dark mound with sparse sprouts ([`moss2-log-dark-mound-fail.jpg`](stills/moss2-log-dark-mound-fail.jpg)); dew drops are white balls; the hero leaf looks like cut paper ([`moss2-hero-leaf-paper-fail.jpg`](stills/moss2-hero-leaf-paper-fail.jpg)); background blobs are stuck to the screen.

### Forest 6, moss 3, cell 4 results

- Worked: opening valley has evening sun and green slopes, 22 s a frame instead of 157 s. Moss from 18 cm to 5 mm is lush. Leaf and cell share one look at last.
- Failed: the dive between the crowns is blue-grey murk; the log floats on an empty plain; the first blended movement frame crashed because the code started a Python without the picture library.
- Coordinator's fault: about 14 minutes lost because finished pictures were stuck in a browser download and the wait had no alarm.

### Speed after two hours, against the Gemini film

- Coding rounds started in the first 2 hours: DeepSeek 19, Gemini 10. Average round: DeepSeek about 12 min (16 finished rounds), Gemini about 10 min (22 rounds). DeepSeek's last four: about 5 min.
- Not a like-for-like race: three workers against two, G4 ready from the start against a two hour wait, and a brief that holds the lessons of two films.

### Cell 5 results: approved

- 93 movement frames from the leaf to the nucleus in under 4 minutes on the G4. No jump or brightness step found between frames. Leaf and cell versions differ by 0.6 points in brightness where they blend.
- Still open: thin black cracks in one wall, walls a little like plastic, and the join from the moss leaf.

### Forest 7 and forest floor 1 results

- Worked: opening frames 1 to 143 are now clean and green with gold light on the mist ([`forest7-opening-ok.jpg`](stills/forest7-opening-ok.jpg)).
- Failed: the dive is still dark, because the left hill blocks the 10 degree sun, and the forest leaves a bare field round the landing spot ([`forest7-dive-shadow-fail.jpg`](stills/forest7-dive-shadow-fail.jpg)). Forest floor crashed on the first run (minus sign on a node socket).

### Cell 6 results: polish and the join from moss to leaf (7 minutes)

- Worked: the leaf made for the cell part now has the same outline, size and place on screen as the moss thread's leaf at 5 mm ([`cell6-join-sheet.jpg`](stills/cell6-join-sheet.jpg), first and last picture). Wall cracks gone, walls translucent.
- Still open: the colour match, once the moss light is final.

### Forest floor, runs 2 and 3

- Two more crashes in a row from wrong Blender calls (a minus sign on a node socket, an object where a mesh was needed). Remedy: a 40 second smoke test before each full run, and optional groups that may fail on their own.

### Forest 8 results: closed forest, dive still dark (5 minutes of writing, 6 minutes of G4)

- Worked: 77,000 trees close the gap round the target; the opening is unchanged ([`forest8-sheet.jpg`](stills/forest8-sheet.jpg)).
- Failed: the dive got darker, not lighter (median 22 at frame 172 down to 3 at frame 290). DeepSeek's own check counted sunlit tree tops (87%, "OK"), but a camera looking down sees the shaded sides. Render time doubled to 46 s a frame with two light-linked suns.
- Next: a soft sky light that fades in during the dive, and a job that measures and corrects its own brightness on the G4 before the real pictures.

### Forest floor, first pictures (run 4, 85 seconds of G4)

- Worked: light between the trunks from warm to cool, ferns and trees behind the log, moss close-ups unchanged ([`floor4-sheet.jpg`](stills/floor4-sheet.jpg)). The smoke test and the optional groups did their job.
- Failed: every film frame was one flat colour, because the lens was multiplied by 1000 twice (24 kilometres instead of 24 mm); the smoke test did not notice a blank picture. The log is a green slab, the ferns are wires, the ground is bare.
- Next: unit fix, a real log and ferns, a full forest floor, a blank-picture alarm, and light that calibrates itself on the G4.

### Forest 9: calibration that turned nothing (12 minutes of G4, stopped by the coordinator)

- The job raised the sky light from 0.05 to 600 and measured the same picture six times: old keyframes overwrote the value at render time. DeepSeek's loop did not notice that its knob had no effect.
- Also found in review: the sun's shadow set switched at frame 144, a visible jump in one unbroken shot. Next: ramps instead of switches, and a check that the knob works before calibrating.

### Forest floor 5: the best step so far (8 minutes of writing, 3 minutes of G4)

- Worked: self-calibrating light. All 15 pictures landed within 3 points of the brightness targets in one run, with morning light between the trunks ([`floor5-sheet.jpg`](stills/floor5-sheet.jpg)).
- Still open: moss on the log in rectangles, a bald patch in the moss, bare ground, ladder-like young trees.

### Forest 10: the light calibrates (3 minutes of writing, 8 minutes of G4)

- Worked: with the knob connected, three rounds brought five of six test frames within 0.1 point of their brightness target (before: 26 points too dark).
- Failed: the job stopped before the pictures because of a strict limit the coordinator had asked for. Next: clamp and go on.
- The G4 was shared with other work during this round.

### Floor 6: better close up, worse at a metre (7 minutes of writing, 5.5 minutes of G4)

- Worked: the bald patch is gone, the hero leaf is yellow-green, light within 3 points of all targets, no pops in the motion check.
- Failed: the new "ragged moss tongues" are flat polygon plates that look like lily pads, ground cushions look like cobblestones, bark like giraffe skin. DeepSeek's own checks all passed. Next: cover log and ground with instanced tiles of its own good moss shoots.
- Picture: [`floor6-sheet.jpg`](stills/floor6-sheet.jpg)

### Forest 11: a typo in a log message (3 minutes of writing, 4 minutes of G4)

- Failed: an unescaped percent sign in a print crashed the job after the first calibration round; no pictures. The local checks had not run that branch. Next: every branch is run once with fake numbers, and an error in the calibration may no longer stop the pictures.

### Floor 7: the log is real moss now (5.5 minutes of writing, about 4 minutes of G4)

- Worked: about 5,500 instanced tiles of DeepSeek's own moss shoots replace the flat plates; Voronoi bark replaced by stretched noise; orange horizon gaps gone; 2 to 5 seconds per 720p frame; no pops.
- Failed: tiles on the log sit in rows, ground still looks like painted mounds with moss balls. The coordinator's limit of 6,000 tiles was part of the cause; raised to 60,000.
- Picture: [`floor7-sheet.jpg`](stills/floor7-sheet.jpg)

### Pause: usage limit (3:28 PM to 4:00 PM)

- After about 270 worker minutes the Ollama subscription's session limit was used up in the middle of floor round 8. It resets by itself; no credits were bought. The turn is continued in the same thread, so the cache stays.
- 98.7% of all input came from the cache so far.

### Dive rounds 11 and 12, leaf round 7

- Leaf/cell: film renderer and an automatic colour match to the moss written in under 6 minutes.

### Forest 12: the numbers are right, the picture is wrong (2 minutes of writing, about 13 minutes of G4)

- Worked: the job is robust now, all medians within a few points, no pops in the motion check.
- Failed: brightness was fitted by turning up a sky light frame by frame, which gave flat yellow-green light and a black hole at frame 205; it doesn't match the approved forest floor. Lesson: a brightness target alone is not a look; colour balance left and right needs targets too.
- New plan from the coordinator: change scenes inside a bank of morning mist at treetop height.
- Pictures: [`forest12-sheet.jpg`](stills/forest12-sheet.jpg), [`forest12-vs-floor7.jpg`](stills/forest12-vs-floor7.jpg)

### Leaf 7: the match never ran (6 minutes of writing, 1.5 minutes of G4)

- Failed: an old argument check rejected the new mode, and the "errors never stop the job" rule turned that into a warning. DeepSeek had tested the calibration with fake numbers, but not its own command line.

### Leaf 8: the moss leaf becomes living cells (3 minutes of writing, 5 minutes of G4)

- Worked: colour and brightness match the moss scene within 2 points where they overlap; light, walls, fresh green and chloroplasts appear one after another.
- Failed: a faint second leaf outline during the crossfade. Next: blend later, when the leaf fills the picture.
- Picture: [`leaf8-blend.jpg`](stills/leaf8-blend.jpg)

### Forest 13: through the morning mist (7 minutes of writing, 9 minutes of G4)

- Worked: the fall through a bank of mist looks natural, and the valley scene now emerges looking like the forest floor scene. Render preparation per frame dropped from 3.6 to 0.4 to 0.8 seconds.
- Failed: before the mist, trees outside a circle around the clearing are lit flat and olive, those inside are nearly black.
- Before rendering, the coordinator caught a mistake by arithmetic: the mist would have been 38% instead of 93% dense.
- Picture: [`forest13-sheet.jpg`](stills/forest13-sheet.jpg)

### Floor 8: a real forest floor (12 minutes of writing over two turns, about 7 minutes of G4)

- Worked: moss placed by blue noise instead of rows, 31,000 moss tiles and 36,500 needle clumps on the ground, twigs, cones, leaves; approved. Still about 4 to 6 seconds per 720p frame.
- Picture: [`floor8-sheet.jpg`](stills/floor8-sheet.jpg)

### Leaf 9: clean blend (4 minutes of writing, about 8 minutes of G4)

- Worked: no ghost edge, colours of the two scenes within 2 points, no pops; a 1080p frame takes 2 to 5 seconds.
- Failed: a faint curved seam where the old leaf outline was, with stretched cells.

### Forest 14: even light on the dive (3 minutes of writing)

- Failed: stopped before the first picture; a helper returns more values than the new line expects. Not visible without Blender.

### Forest 14b: fix (1 minute of writing)

- DeepSeek removed the wrong line and wrote its own small checker that compares every helper call with the helper's return values.

### Floor 9: mist at the join (4 minutes of writing, 5.5 minutes of G4)

- Worked: the forest scene matches the valley scene's mist within 3 points after two automatic rounds; motion even; approved.
- Picture: [`join-valley-floor.jpg`](stills/join-valley-floor.jpg)

### Forest 14b: one light for all trees (12.5 minutes of G4 beside the film render)

- Worked: no circle between frames 143 and 213, haze and colours match the forest floor.
- Failed: the circle returns from frame 222 because the coordinator had frozen the later frames too early; treetops lost their sunlit tips.
- Picture: [`forest14-sheet.jpg`](stills/forest14-sheet.jpg)

### Leaf 10: one continuous cell net (12 minutes of writing)

- DeepSeek drew the net as a flat picture, looked at it 11 times and corrected it itself before handing over.

### Film render started 4:41 PM with the forest part, three at a time, 8 to 17 seconds per 1080p frame each.

- Leaf 10 result: seam gone, approved. Neighbouring frames change evenly. One test picture failed on a size mismatch that only the test script has.
- Picture: [`leaf10-blend.jpg`](stills/leaf10-blend.jpg)

### Forest 15: sunlit tips (3 minutes of writing, 19 minutes of G4 beside the film render)

- Worked: no circle anywhere; golden treetops at frames 165 to 195.
- Failed: from frame 205 no sun reaches the trees, the picture turns grey. Changing one setting per full round is too slow here, so the next round renders three variants side by side.
- Picture: [`forest15-sheet.jpg`](stills/forest15-sheet.jpg)

### Forest 16: three sun heights side by side (3.5 minutes of writing)

- DeepSeek confirmed by arithmetic: 25% of the treetops were shaded by a hill, 61% by other trees.

### Film, forest part: 585 frames in about 45 minutes, nothing missing

- The coordinator's flicker check on all frames found one hidden bug: from frame 813 Blender's 1 mm minimum lens silently narrows the view by a third, so the zoom speeds up abruptly and does not fit the cell scene. Single stills had not shown it.
- Two old test pictures were lying in the film folder and would have been used; moved aside in time.
- Picture: [`film-forest-part.jpg`](stills/film-forest-part.jpg)

### Forest 16 result: the variants showed the cause at one glance (about 7 minutes of G4)

- 522 trees had been told not to cast shadows so that sun shafts reach the clearing; their neighbours stood in full light. Four rounds had treated symptoms. Lesson: when a look fails twice, render variants with one part switched off.
- Picture: [`forest16-variants.jpg`](stills/forest16-variants.jpg)

### Floor 10: camera fix at the leaf (6 minutes of writing, 9 minutes of G4 with 44 film frames)

- Worked: view angle constant to the last digit, largest step between neighbouring frames is now even; crossfade moved to frames 842 to 854, after the leaf edge has left the picture. Approved.
- The coordinator corrected two slips in the job script by reading it (a 20 minute wait for frames that never come, missing execute rights).
- Picture: [`leaf-join-final.jpg`](stills/leaf-join-final.jpg)

### Forest 17: the dive works (2 minutes of writing, about 11 minutes of G4)

- Worked: all trees shade each other, dark bodies, golden tips, sun shafts on the clearing from a lamp of their own. Approved.
- Left: the exposure curve had not converged, a brightness bump at frame 268.
- Picture: [`forest17-sheet.jpg`](stills/forest17-sheet.jpg)

### Film, cell part: 289 frames in 15 minutes

- Nothing missing, no jump and no flicker in the check of all frames.
- Picture: [`film-cell-part.jpg`](stills/film-cell-part.jpg)

### Forest 18: brightness curve of the dive (79 seconds of writing), stopped after about 33 minutes of G4 shared with the film render

- Failed: the exposure keys sat on a limit of 0.75 stops, so frames 158 to 195 and 222 to 240 did not change between rounds. The loop only printed warnings and went on.
- Worked: the separate brightness for the mist brings the join down towards the forest scene.
- Lesson for the coordinator: the limit was visible in the code before the run, and the rounds were only looked at when the person asked.

### Forest 19: brightness curve again (77 seconds of writing, about 19 minutes of G4 shared with the film render)

- Worked: wider limit, keys that hit a limit are dropped, 9 of 10 keys on target after 3 corrections, the mist now falls to the brightness of the forest scene. Approved.
- Coordinator: smoothed the curve between frames 205 and 282 with a small script of its own, because the code's check still found the climb after frame 213 too fast. Frames 144 to 204 were already rendering in the film.
- Picture: [`forest19-sheet.jpg`](stills/forest19-sheet.jpg)

### Film, opening and dive: 282 frames in 1 hour 47 minutes, delivered 7:47 PM

- Nothing missing, no jumps. The valley meets the forest floor in the mist between frames 264 and 278 without a step in brightness.
- Known weak spots: the picture is nearly blank in the mist for about half a second (around frame 270), and the light dims a little faster from frame 144 on.
- Picture: [`film-opening-part.jpg`](stills/film-opening-part.jpg)

## Result

- 46.0 seconds, 1,104 frames, 24 frames a second, 1920x1080. Whole film: [`film-whole.jpg`](stills/film-whole.jpg). The verdict came later: [the weakest of the three, and still a really good job](../../../../README.md#the-verdict).
- From the first prompt at 12:11 PM to delivery at 7:47 PM: 7 hours 36 minutes, with a 30 minute stop at the session limit of the Ollama plan, and with the G4 shared with another job for part of the afternoon.
- DeepSeek: 326 worker minutes over three threads (some ran side by side), 11.4 million fresh input tokens, 683.7 million read from the cache (98.4%), 3.7 million written.
- Film render on the G4: 2 hours 48 minutes, plus 10 minutes to redo 44 frames. Test renders ran beside it, so these times are for a shared GPU. Test time is given per round above, not as a total.
- What the coordinator did itself: small fixes in job scripts, the last smoothing of the brightness curve, putting the film together and all checks. All scene code is DeepSeek's.
