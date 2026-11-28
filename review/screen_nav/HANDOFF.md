# Blinded ball-screen review: handoff

**Who:** someone who watches NBA film and can call ball-screen coverages (a coach, scout or video coordinator).
Two independent reviewers are better than one (inter-rater agreement is computed). Do not show reviewers
`key.json` or SCREEN_NAV.md results.

**What to send:** `review/screen_nav/index.html` only (self-contained, about 340 KB; open it in any browser, works
offline). Time: about 45–60 minutes for 90 clips.

**Instructions for the reviewer:**
1. Enter your initials (top right). Play each clip (space bar; arrow keys step frames; 0.5×/0.25× speed button).
2. Answer: is there an on-ball screen; mark the contact frame; handler, screener and the handler's defender; the
   screener's defender's coverage; how the handler's defender navigated; any data problems you see. "Unclear" is
   a valid answer — please don't guess.
3. Offense attacks the hoop on the right. Hollow markers are interpolated positions (estimated error shown).
4. Answers save in your browser as you go. When finished, click **Export answers** and send back the JSON file.

**What is in it:** 90 clips from 2026-01-19 to 2026-03-22 (development period, never the test period): 60
detected screens stratified by detector coverage label × response tercile, 10 with low defender-assignment
confidence, 10 with an interpolated coordinate at the screen frame, and 10 decoys the detector did not call screens.
Clip order, player labels (O1–O5, D1–D5) and the screen's position within the clip are randomized.

**When answers come back:** save them as `review/screen_nav/labels_<initials>.json` and run
`python screen_nav_review.py score review/screen_nav/labels_*.json` → `review_scores.json`: detection precision
(detected clips called screens), decoy false-negative rate, timing within 0.4 s, handler / screener / defender
agreement, coverage agreement, data-problem counts, inter-rater agreement. The SCREEN_NAV.md gate: precision ≥ 80%
and handler's-defender agreement ≥ 90%.

Rebuild (deterministic, seed 0): `python screen_nav_review.py build`.
