# HANDOFF — FFTT04D desktop (for Claude Code)

Read this first. It captures desktop-specific context that isn't obvious from the code.
Date: 2026-06-13 (sessions through 2026-10-14 are at the top, newest first; from 2026-10-29 on they are appended at the BOTTOM of this file).

## SESSION 2026-10-14 — autonomous resume-paused-work: no-op (5th in a row; nothing stranded, nothing actionable without a device or user choice)
State on arrival: D=`port_windows` 7ac3cee, M=`blue_sky` 1e65392, L=`main` 942d9c7, all clean and in sync with origin (nothing to push).
`adb devices` empty, no java/gradle running. `phoneme_segment_edits.json` still 07-10 11:28 (no new Tier-B edits); `device_ingest/` still
827 files (newest 07-08). No build run, no codebook/JSON touched. Same four STILL OPEN items, all gated on the user or a phone.

**Open next (unchanged):** device test of the retrained vote (user + phone); then decide whether the capture-time gate or the display merge is wanted.

## SESSION 2026-10-13 — autonomous resume-paused-work: no-op (nothing stranded, nothing actionable without a device or user choice)
State on arrival: D=`port_windows` 7cf4257, M=`blue_sky` 1e65392, L=`main` 942d9c7, all clean and in sync with origin (nothing to push).
`adb devices` empty (no phone). `device_ingest/` still 827 files. No build run, no codebook/JSON touched. Re-read the STILL OPEN
list; the same four items remain and none is autonomously completable (phone test of the retrained vote; capture-time gate; segment-edit
retrain validation needing Tier-B edits meeting (a)+(b); mobile breathing/snoring display merge, a user preference).

**Open next (unchanged):** device test of the retrained vote (user + phone); then decide whether the capture-time gate or the display merge is wanted.

## SESSION 2026-10-12 — autonomous resume-paused-work: no-op (nothing stranded, nothing actionable without a device or user choice)
State on arrival: D=`port_windows` 9f2befb, M=`blue_sky` 1e65392, L=`main` 942d9c7, all clean and in sync with origin (nothing to push).
`adb devices` empty (no phone), no java/gradle running. `phoneme_segment_edits.json` unchanged since 07-10 11:28. `device_ingest/` is
at `D:\AndroidProjects\device_ingest` (not `data/`), still 827 files, newest 07-12. No build run, no codebook/JSON touched.
Re-read the STILL OPEN list: phone test of the retrained vote (user + phone), capture-time gate (waits on AutoReject field validation),
segment-edit retrain validation (needs Tier-B edits), mobile breathing/snoring display merge (user preference). None autonomously completable.

**Open next (unchanged):** device test of the retrained vote (user + phone); then decide whether the capture-time gate or the display merge is wanted.

## SESSION 2026-10-11 — autonomous resume-paused-work: no-op (nothing stranded, nothing actionable without a device or user choice)
State on arrival: D=`5f19f0e`, M=`1e65392`, L=`942d9c7`, all clean with no unpushed commits (`git status -sb` shows no ahead marker),
`adb devices` empty (no phone). No build run, no codebook/JSON touched. Re-read every STILL OPEN item; none is autonomously
completable: phone test of the retrained vote (user + phone); capture-time gate (waits on AutoReject field validation); segment-edit
retrain validation (needs Tier-B edits meeting (a)+(b)); harvest under-scoring already answered 10-09 with no consumer to change;
mobile GroundTruthBucket breathing/snoring display merge (user preference, deliberately not decided unilaterally).

**Open next (unchanged):** device test of the retrained vote (user + phone); then decide whether the capture-time gate or the
mobile display merge is wanted.

## SESSION 2026-10-10 — autonomous resume-paused-work: no-op (nothing stranded, nothing actionable without a device)
State on arrival: D=`b892231`, M=`1e65392`, L=`942d9c7`, all clean and in sync with origin (nothing to push), zero java.exe,
`adb devices` empty (no phone). No build run, no codebook/JSON touched.
Re-read every STILL OPEN item: the phone test of the retrained vote needs the user + a phone; capture-time gate (a)
waits for AutoReject field validation; impulse veto on M is conditional on device false alarms; the 4th-vote
codebook fraction (b) is an expensive out-of-fold research item the user has not asked for; segment-edit retrain
validation needs Tier-B edits that satisfy (a)+(b) in the 2026-10-08 note. None is autonomously completable.

**Open next (unchanged):** device test of the retrained vote (user + phone); then decide whether (a) or (b) is wanted.

## SESSION 2026-10-09 — autonomous resume-paused-work: why harvest sub-clips under-score (answered, read-only)
State on arrival: D=`fc0a4c1`, M=`1e65392`, L=`942d9c7`, all clean/up-to-date, zero java.exe, `adb devices` empty.
Took the 10-08 open question. Paired every harvest segment with the same span cut from its parent's
`ALLDATA_decoded.json` word (175,111/175,483 parents found). coughScore>0, cough_confirmed: decoded alone 40.3 % →
span-from-parent **53.2 %** → whole parent 61.4 %; found_in_other: 11.0 → **7.5** → 6.8 %. So the isolated decode
(HuBERT with no surrounding audio) costs about −16 pp on 4–7-window segments and adds false positives. Short spans
are also genuinely N/V-heavy even with context (46 % at 4–7 windows vs 62 % at 16+). `?` windows are not the cause.
**If the harvest is ever used:** score segments by slicing the parent decode, or pad with about 1 s of context before
HuBERT. Never use `harvest_decoded.json` per-segment coughScore as a label. No code change (nothing consumes it).
Script/output/RESULTS.md: `data/_harvest_subclip_check_20261009/`.

**Open next:** device test of the retrained vote (user + phone); capture-time gate after AutoReject is field-validated.

## SESSION 2026-10-08 — autonomous resume-paused-work: harvest_decoded.json refreshed with the live codebook
State on arrival: D=`4d48e47`, M=`1e65392`, L=`942d9c7`, all clean/up-to-date, zero java.exe, `adb devices` empty.
Phone test of the retrained vote still blocked (no device). Took the only non-device open item: the stale 07-07
`harvest_decoded.json` (pre-09-29 numbering, no `coughScore`/`impulseP`).

- Decode-only over `cough_harvest/` with live `p3_phonemes.json` + HuBERT/CUDA (24 min, 175,483/175,483, 0 skipped),
  installed over `data/codebooks/harvest_decoded.json`. Live codebook md5-unchanged; 0 of 15 feedback ids are harvest
  ids, so no training label moves. Restart a running desktop app to see it. Build index 308 ('W'), no jar.
- coughScore>0: cough_confirmed 40.3 %, cough_found_in_other 11.0 %, cough_unknown 20.8 % (impulse veto removes
  <1.5 pp each). Buckets separate, but recall on "confirmed" harvest sub-clips is low vs whole clips (70–78 %) —
  short segments decode mostly N/V. Open question, not chased.
Everything (old file = revert, log, compare.py/.txt, RESULTS.md): `data/_backup_pre_harvest_refresh_20261008/`.

**Open next:** device test of the retrained vote (user + phone); capture-time gate after AutoReject is field-validated;
optional: why short harvest sub-clips under-score (coughScore on sub-clips vs their parent clips).

## SESSION 2026-10-07 — autonomous resume-paused-work: CoughVote models retrained on clean labels + deployed to M (untested); device evals re-run
State on arrival: D=`33a593d`, M=`019a8ba`, L=`942d9c7`, all clean/up-to-date, zero java.exe, `adb devices` empty.
Picked up the 10-05 "open next". Everything except the phone test needed no device, so it was done.

1. **Retrain + deploy (M `1e65392`, APK `FFTT04M_20261007_021435.apk`, letter 'd').** Backed up
   `data/codebooks/{cough_vote,device_cough_head}.json` (+md5) to `data/_backup_pre_vote_retrain_20261007/`, then plain
   `:desktop:deviceCoughGate -Dvote.groupday=true` on the 1,354 user-labelled clips (392 / 962). Day-grouped OOF
   @90 % recall: VOTE LR FP **5.2 %** (was 32.2 on the polluted set), in-domain head 5.7 %, DSP-only fallback 51.2 %.
   New `headMean` 0.292 (was 0.462). Copied byte-identical into `FFTT04M/app/src/main/assets/`. Hit the documented
   stale-incremental-cache gotcha (`rm -rf app/build/kotlin` fixed it).
   - **New in the trainer (D `2a83c91`): reject-threshold sweep** in AutoReject's terms (drop when P(cough) < t):
     0.10 → 3.6 % coughs lost / 56 % non-coughs rejected, **0.20 (default) → 6.6 / 87.5**, 0.26 → 8.4 / 92,
     0.35 → 9.7 / 94.5; 90 %-recall point ≈ 0.37. Gallery "Reject sensitivity" preset labels now carry these
     numbers (the old "0.26 ≈ 90 %-recall point" claim was the polluted model's). Default unchanged at 0.20.
   - **NOT device-tested.** Install the APK, confirm both assets load (`diagnose()` shows `vote P(cough)` and, with
     the HuBERT model downloaded, a `head` term), watch rejected/ for a day. Revert = copy the backup files back into
     `data/codebooks/` and `app/src/main/assets/`.
2. **`deviceHubertEval` / `deviceEval` re-run on clean labels (D `4bd339c`).** Both CLIs double-counted the 227 clips
   present in both `p3/` and `device_ingest/` (1,581 rows for 1,354 clips — the trainer already de-duplicated), and
   `deviceEval` treated the gradle task's blank `device.dir` passthrough as a directory and found NO clips (same bug
   class as `958f6c5`, fixed in the other CLI then, not this one). Fixed both + per-label keys now use user text.
   Clean, id-hash folds, FP @90 % recall: LINEAR 5.9 (was 54.7), MLP 3.4 (37.2), **transfer-init 2.7** (37.4 — now a
   real small gain, not a wash), DSP-only 27.7 (40.0), FUSED HuBERT+DSP 2.6 (33.3). Whole-clip forest alone: FP 100 %
   at thr 0.5, 80.7 % at 0.7 — the capture gate is useless in-domain, which is why the vote exists.
3. Stale 10-05 output dirs moved to `data/_impulse_veto_20261005/_stale/` (RESULTS.md there updated).

jar **'V'** (build index 307). LIVE codebook (`p3_*.json`), decodes, `phoneme_segment_edits.json`, `impulse_veto*.json`
untouched. Everything: `data/_vote_retrain_20261007/RESULTS.md`.

**Open next:** device test of the retrained vote (needs the user + a phone; see 1); impulse veto on the M app only if
device impulsive false alarms matter; `harvest_decoded.json` (07-07) stale; capture-time gate
(`CoughClassifier.isCough`) is still forest-only — the DSP-only vote (FP 51 %) would beat it (62 %) even without
HuBERT, but it is the real-time hot path, so do it after AutoReject is field-validated.

## SESSION 2026-10-05 — autonomous resume-paused-work: impulse veto shipped; device "manual" labels were half machine text
State on arrival: D=`d0ffed9`, M=`019a8ba`, L=`942d9c7`, all clean/up-to-date, zero java.exe, `adb devices` empty.
Picked up the 10-04 "open next" (post-codebook whole-clip impulse discriminator). Two results.

1. **`ImpulseVeto` (D `c0ab15b`).** Logistic head on the mean-pooled HuBERT clip embedding, a SPECIALIST (coughs vs
   impulsive clips only); it may only REMOVE a cough call: `coughScore > 0 AND pCough >= tau` (0.1, `-Dimpulse.tau`).
   Grouped out-of-fold (participant / source recording / device-day), coughScore alone → with veto (tau 0.1 / 0.2):
   **impulse FA 32.3 → 7.1 / 3.1 %** (gun_shot 47.7 → 9.7 / 3.7), coswara recall 78.2 → 77.9 / 77.7, coughvid
   56.2 → 56.1, **device recall 82.1 → 79.7 / 78.3**, device not-cough FA 10.4 → 8.4. Breath/speech FA unchanged.
   - Trainer `:desktop:impulseVeto` (cached `clipemb_*.bin`, no GPU, ~15 s) → `data/codebooks/impulse_veto.json`
     + `impulse_veto_scores.json` (both NEW files, written this session; delete them to switch the veto off).
     `-Dveto.eval=<dir> -Dexclude.ids=<file>` = experiments that leave `data/codebooks` alone.
   - `PhonemeCodebookCli` (HuBERT mode) writes `impulseP` per decode record from the same HuBERT pass (parity with
     the cache: max diff 0.0013 over 932 clips). Grid: tooltip shows the veto, "Likely cough (unlabeled)" excludes
     vetoed clips (7,434 unlabelled p3 clips: 30.2 → 28.5 % listed). Existing decodes use the sidecar scores.
   - Dead ends, both recorded in the `ImpulseVeto` header: envelope-shape features learn the RECORDING FORMAT
     (in-dataset impulse FA 32 → 6 %, but 98 % of device coughs vetoed); and my first optimiser (fixed GD step 1.0)
     saturated the head at 0/1 — holdout AUC still 0.97, device clips a coin flip. Step is now 1/L (power iteration).
2. **Label pollution (D `eb1dd3e`) — the bigger finding.** `manual_comments.json` also holds the M app's
   machine-written `auto-match (top 3): …` text, and `CoughTruth.fromManual` keyword-matched the whole string. Of the
   **2,711** device clips `DeviceEvalCli` / `DeviceHubertEvalCli` / `DeviceCoughGateCli` treated as hand-labelled,
   only **1,354** (392 cough / 962 not) carry text the user typed. `fromManual` now reads user text only
   (`CoughTruth.userText`). Re-measured `:desktop:deviceCoughGate -Dvote.nosave=true`, FP @ 90 % recall:
   in-domain HuBERT-MLP **33.2 → 3.4 %** (5.7 % with `-Dvote.groupday=true` day-grouped folds), VOTE LR
   **32.2 → 4.1 %** (5.2 %). **The "33 % in-domain FP floor / only more labelled data helps" conclusion of the
   07-10…07-12 sessions was label noise.** The codebook was never affected (`cleanLabel` already stripped the dumps).

jar **'N'** (build index 299). LIVE codebook (`p3_*.json`), decodes, `phoneme_segment_edits.json`,
`cough_vote.json`, `device_cough_head.json` untouched (md5-checked). Everything: `data/_impulse_veto_20261005/RESULTS.md`.

**Open next (needs the user + a phone):** the M app still bundles `device_cough_head.json` / `cough_vote.json`
trained 07-12 on the polluted labels. Retrain = plain `:desktop:deviceCoughGate` (it OVERWRITES those two files in
`data/codebooks/` — back them up first), copy to `FFTT04M/app/src/main/assets/`, rebuild, device-test AutoReject.
Also open: re-run `:desktop:deviceHubertEval` / `deviceEval` on clean labels (their recorded numbers are polluted
too); impulse veto on the M app (only if device impulsive false alarms turn out to matter); `harvest_decoded.json`
(07-07) stale. `data/_impulse_veto_20261005/` has stale output dirs listed at the end of its RESULTS.md — delete.

## SESSION 2026-10-04 — autonomous resume-paused-work: impulsive-noise negatives in the codebook — measured NEGATIVE
State on arrival: D=`c085488`, M=`019a8ba`, L=`942d9c7`, all clean/up-to-date, zero java.exe, `adb devices` empty.
Picked up the 10-03 "open next": impulsive negatives in the next codebook rebuild.

- New `AutoLabel.IMPULSIVE` (urban8k gun_shot/dog_bark + 12 ESC-50 categories → `noise`, `isImpulsive(id)`) and
  `-Dimpulse.cap=N` (own fragment budget for impulsive auto clips, gradle passthrough added).
- Source-level holdout (932 impulsive clips by urban8k fsID / ESC-50 srcID) + coswara holdout → `exclude_all.txt`.
  Three tagged rebuilds (ctrl0 / imp500 / imp2000, ~3 min each on CUDA) + 4-set decodes (~8 min each).
- **Result: negative, monotonic in the budget.** imp2000 halves impulse FA at thr 0 (32→18 %) but coswara cough
  recall falls 78→61 %; at EQUAL recall impulse FA gets WORSE (30 ctrl → 36 / 38 %), speech FA 6→13/23 %.
  Cough windows decoded `N` 3.9→9.3 %: a cough's explosive phase shares HuBERT phonemes with knocks/shots.
  Control ≈ live codebook, so it is the budget, not variance.
- Shipped default OFF; with it off ESC-50 impulsive clips are skipped, so the default rebuild trains on the exact
  pre-10-04 set. Other AutoLabel consumers (atlas exemplars, UnsupervisedCluster eval) now see ESC-50 impulsive
  clips as `noise` — accurate, display/eval only. jar **'s'** (build index 278).
- LIVE codebook (`p3_*.json`), decodes and `phoneme_segment_edits.json` untouched; no backup needed.
Everything: `data/_impulse_negatives_20261004/` (RESULTS.md, make_holdout.py, ab_eval.py, decode_sets.sh, cb/, dec/).

**Open next:** impulsive rejection should be a post-codebook whole-clip discriminator (single burst vs cough's
burst + voiced tail), not codebook classes; device `.phon` coughScore validation (needs device);
`harvest_decoded.json` (07-07) stale.

## SESSION 2026-10-03 — autonomous resume-paused-work: ALLDATA redecoded (live codebook); music/speech/impulse negatives measured
State on arrival: D=`60cb090`, M=`019a8ba`, L=`942d9c7`, all clean/up-to-date, zero java.exe, `adb devices` empty.
No code change, no codebook rebuild (`p3_*.json`, `phoneme_segment_edits.json` untouched).

1. **`ALLDATA_decoded.json` refreshed** — decode-only with the live `p3_phonemes.json`:
   `:desktop:phonemeCodebookCli -Dhubert.feat=true -PuseOnnxGpu --args="D:/AndroidProjects/ALLDATA
   D:/AndroidProjects/data/fractionation/ALLDATA/Spectral_Flux_Onset_segments.jsonl alldata_20261003
   D:/AndroidProjects/data/codebooks/p3_phonemes.json"` (33 min CUDA, 75,705/76,132 decoded, 427 skipped
   degenerate → 414 ids from the 07-07 file now have no decode). Output moved out of `data/codebooks/`, then
   copied over `ALLDATA_decoded.json`. No id overlap with p3/harvest decodes; the 7 confirmed feedback clips
   are covered by `decode_feedback_labels.json`, so no training label moves. The gradle run bumped the build
   index to 262 ('c') without a jar; the shipped jar is still 'a'. Restart a running desktop app to see it.
2. **coughScore per negative category** (`negatives_by_category.py`, training ids excluded), λ=0.4 false-alarm
   rate: **urban8k street_music 0.3 %, old-time-radio speech 0.4 %** (the "music/out-of-domain speech" item is
   now measured), steady urban noise ≤6 %, coswara breathing 10.7 %, **impulsive sounds are the weak spot**:
   gun_shot 42 %, dog bark 27 %, esc50 knock/can-opening/rooster/dog 40–45 %. Recall on ALLDATA: coswara
   cough 70.0 %, coughvid 56.0 % (the 07-07 codebook gave 82/68 but probably trained on more of these clips).
Everything (backup of the old decode, log, script, old/new tables, RESULTS.md): `data/_backup_pre_alldata_refresh_20261003/`.

**Open next:** an impulsive-noise negative class (gun_shot/dog_bark/knock) in the next codebook rebuild, then
re-run the table + coswara holdout; device `.phon` coughScore validation (needs device); `harvest_decoded.json`
(175k, 07-07) is also stale numbering if anyone uses its tooltips.

## SESSION 2026-10-02 — autonomous resume-paused-work: p3 decode refreshed; confirmed-label relabelling bug fixed
State on arrival: D=`8316f76`, M=`019a8ba`, L=`942d9c7`, all clean/up-to-date, zero java.exe, `adb devices` empty.

1. **Bug (fixed, D `4d415c4`, jar 'a', build index 260):** `confirmedLabels` turned a "decode correct" verdict
   into the `classLabel` of whichever `*_decoded.json` was NEWEST at rebuild time, not the class the user saw.
   Refreshing p3 would have flipped 2 of the 3 confirmed device clips voice→croup as training labels (the
   7 confirmations total; coughvid ones likewise were silently re-resolved when ALLDATA was redecoded 07-07).
   `DecodeFeedback` now also writes `data/codebooks/decode_feedback_labels.json` (id → class at confirm time);
   `confirmedLabels` prefers it, glob = fallback. The 7 existing confirmations were frozen to their
   pre-refresh labels (5× voice, dry hacking, sneeze).
2. **`p3_decoded.json` refreshed** — replaced the 07-07 file with `_indomain_check_20260930/p3score_20260930_decoded.json`
   (same 10,088 ids, live 09-29 codebook, carries `coughScore`; no id overlap with ALLDATA/harvest). 40% of
   dominant letters / 45% of class labels change → grid tooltips now match the live codebook numbering for p3.
3. **`p3_phoneme_fft` atlas** — old dir+json moved to backup, `:desktop:phonemeFft -PuseOnnxGpu` regenerated: 253/256
   phonemes covered (32,810 class-matched clips, 39 min on CUDA). The gradle run bumped the build index to 261
   ('b') without producing a jar — the shipped jar is still 'a'.
Backup of everything replaced: `data/_backup_pre_p3refresh_20261002/` (old p3_decoded.json, decode_feedback.json,
p3_phoneme_fft/ + .json). A running desktop app must be restarted to see the new decode/atlas.

**Open next:** `ALLDATA_decoded.json` (76k clips, 07-07) still stale — needs a heavy decode-only run, then MOVE the
output name into place deliberately; device `.phon` coughScore validation (needs device); music negatives unmeasured.

## SESSION 2026-10-01 — autonomous resume-paused-work: coughScore consumed (grid + M app), decode-glob hazard fixed, λ checked on speech
State on arrival: D=`3a4eef8`, M=`60f7286`, L=`942d9c7`, all clean/up-to-date, zero java.exe. Worked the four
non-device-gated follow-ups from 09-30. No codebook rebuild; `p3_*.json` and `phoneme_segment_edits.json` untouched.

1. **Grid uses coughScore** (D `36c1c48`, jar **'Y'**, build index 258). Rule moved to shared `CoughScore.kt`
   (CLI behaviour identical). The grid computes it at READ time from the decode word with Tier-B edits overlaid,
   against the live codebook's letter→class map — the production decodes (07-07) predate the field. Valid on that
   stale `p3_decoded.json`: 568 manual clips @λ=0.4 → acc 87.9 / recall 87.3 / reject 88.2 %. Tooltip shows
   `cough score +0.23 → cough`; new **Show: Likely cough (unlabeled)** filter = unlabelled clips scoring > 0.
2. **M app mirror** (M `019a8ba`, APK `FFTT04M_20261001_021554.apk`). `Decoded.coughScore`, persisted in `.phon`,
   shown in the gallery. **Display-only** — AutoReject/CoughVote unchanged, since λ was never validated on the
   (June) mobile codebook + Spectral-Flux fractionation. Old `.phon` files show it after re-decode. Not device-tested.
3. **λ on speech negatives** — held-out participants' counting/vowel clips: λ=0.4 rejects **94.9 %** of speech
   (dominant letter 96.9 %), λ=0 only 61.7 %. Default 0.4 confirmed. Vowels weakest (91.2 %). Detail + table:
   `data/_coswara_holdout_20260929/RESULTS.md` (2026-10-01 section), `speech_lambda.py`.
4. **Decode glob hazard fixed.** The four experimental coswara decodes moved out of `data/codebooks/` (to
   `data/_coswara_holdout_20260929/decodes/` and `data/_pull_stage_20260712/`; `eval_coswara.py` path updated).
   `DecodeStore` + `confirmedLabels` now load oldest-first (newest wins on overlap, was unspecified) and
   DecodeStore logs overlaps. **Decode-only CLI runs still write `<tag>_decoded.json` into `data/codebooks/` —
   move them out right after the run** (done for this session's `speechho_20261001`).

**Open next:** validate coughScore on DEVICE `.phon` decodes before letting AutoReject use it (needs device pull);
refresh the stale 07-07 `p3_decoded.json`/`ALLDATA_decoded.json` with a full decode-all (heavy); out-of-domain
speech/music negatives still unmeasured.

## SESSION 2026-09-30 — autonomous resume-paused-work: the dominant-letter rule was the bottleneck, not the codebook (`coughScore`)
State on arrival: D=`b8e2949`, M=`60f7286`, L=`942d9c7`, all clean/up-to-date with origin, zero java.exe,
`adb devices` empty, nothing stranded. No codebook rebuild this session — `data/codebooks/p3_*.json` and
`phoneme_segment_edits.json` are untouched.

**Finding.** Yesterday's holdout table scored one operating point per head: the dominant letter. Re-scoring
the SAME decodes with a continuous score shows that rule is what caps recall. A real cough recording is
mostly not-cough windows (held-out coswara cough clips decode as `?` 34.7%, DH 17.1%, **V 14.6%, SN 10.2%**),
so "most common letter" discards clips whose coughs are outnumbered.

`coughScore = (cough − respiratory S − λ·other not-cough) / all windows`, cough when > 0:
```
  rule (live codebook)        coswara holdout acc/recall/breath-reject   device manual acc/recall/reject
  dominant letter (09-29)        67.0 / 45.8 / 88.4 %                      88.1 / 69.6 / 96.0 %
  λ = 0                          82.8 / 92.8 / 72.7 %                      77.3 / 89.6 / 72.2 %
  λ = 0.4  (shipped default)     81.4 / 78.2 / 84.6 %                      87.6 / 83.1 / 89.5 %
  λ = 1                          68.0 / 44.7 / 91.4 %                      88.4 / 66.7 / 97.3 %
```
Coswara = 4,930 clips / 1,239 held-out participants (AUC 0.929 at λ=0, 0.921 on the participant half not
used for any threshold). Device = 792 manually-labelled p3 clips. λ=0 is the best cough-vs-breath rule but
calls 39% of device noise and 33% of device voice "cough"; λ=0.4 holds in both domains.

**Shipped:** every decode record now carries `coughScore` (additive field; `-Dcough.lambda=X`, default 0.4,
with the gradle passthrough). Verified: the Kotlin field on a fresh p3 decode gives acc 87.8 / recall 83.1 /
reject 89.7 %, matching the Python sweep. Nothing CONSUMES the field yet — the grid still shows
`inferredLetter`. fatJar rebuilt, jar letter **'X'** (build index 257).

**Yesterday's `auto.win=20` "trade", re-read:** same-AUC codebooks (live 0.929 vs 0.917 at λ=0). The
recall collapse in that table was mostly the dominant-letter rule, not the codebook. Default stays off.

**Limits:** λ was picked on these same two sets; the device clips trained the codebook (optimistic);
coswara negatives are breathing only, so out-of-domain speech/music is unmeasured; GPU HuBERT decodes of
identical inputs differ by ~0.2pp.

**Found in passing, NOT fixed:** `DecodeStore` (RecordingsGrid.kt) and `confirmedLabels`
(PhonemeCodebookCli.kt) both glob every `*_decoded.json` in `data/codebooks/`. The three
`coswara_*_20260929_decoded.json` files left there yesterday (plus `coswara_test_decoded.json`) therefore
override the grid's decode for ~5k coswara clips with whichever file lists last. This session's decodes
were moved to `data/_indomain_check_20260930/` to avoid adding to that. Also `p3_decoded.json` /
`ALLDATA_decoded.json` / `p3_phoneme_fft` date from 07-07/07-08 and predate several codebook rebuilds, so
grid tooltip codes no longer correspond to the live codebook's phoneme numbering — a full decode-all +
`phonemeFft` would refresh them (heavy; not run).

**Open next (none device-gated):** (1) make the grid/any consumer use `coughScore` instead of the dominant
letter; (2) mirror the rule into the mobile decode (M app) — it is three counters per word; (3) validate λ
on a third set with speech negatives; (4) the `*_decoded.json` glob hazard above.
Artifacts: `data/_indomain_check_20260930/` (RESULTS.md, `lambda_sweep.py`, both p3 decodes) and
`data/_coswara_holdout_20260929/roc_holdout.py`.

## SESSION 2026-09-29 — autonomous resume-paused-work: the coswara BREATHING class, measured (cross-domain Pareto win)
State on arrival: D=`d9dc076`, M=`60f7286`, L=`942d9c7`, all clean/up-to-date with origin, no stashes,
zero java.exe, nothing stranded. Picked up the lever `data/_pull_stage_20260712/RESULTS.md` ends on —
**"Next lever: add a real breathing class"** — which is pure desktop work and was never device-gated.

**The gap.** `cleanLabel` has merged breath↔snoring since `59073a7` (2026-07-12), but `AutoLabel.forId`
returned **null** for `coswara__…__breathing-*`, so coswara's **5,488 breathing clips had no label at all**
and contributed nothing to the codebook. The merge had no breath supply to merge. Fixed: AutoLabel maps
coswara `breathing-*` and ESC-50 `breathing` → `breathing`, and `trainLabel` now runs the filename
auto-label through the SAME `cleanLabel` as a manual comment (→ the merged respiratory class `snoring`/`S`)
instead of bypassing canonicalization. Also fixed the two copies of `cleanLabel` in `PhonemeFftCli` and
`UnsupervisedCluster` whose comments claim to mirror `PhonemeCodebookCli`'s but had drifted (no breath
clause) — same duplication trap as the pre-`1a8a59f` vertex-window one-liner.

**New measurement infrastructure** (needed, because auto-labelling coswara makes any coswara eval sample
leak-prone): `-Dexclude.ids=<file>` holds listed clip ids out of TRAINING only (with the gradle
`systemProperty` passthrough — the `813fb93` lesson), and every build now writes
`data/codebooks/<tag>_train_ids.txt` (id⇥label) so any downstream eval can prove leakage = 0.

**Held-out sample** `data/_coswara_holdout_20260929/` — 5,003 clips (2,501 cough + 2,502 breathing) from
the first 1,251 sorted coswara uids having both, held out **by participant**; `wav/` is hardlinks into
ALLDATA (no copy); `eval_holdout.py` + `RESULTS.md` live there. Rebuild the wav dir with:
`python -c "import io,os;[os.link('ALLDATA/'+i+'.wav','data/_coswara_holdout_20260929/wav/'+i+'.wav') for i in [l.strip() for l in io.open('data/_coswara_holdout_20260929/holdout_ids.txt')] if i]"` (from `D:\AndroidProjects`).

**RESULT — same 4,930 test clips, same recipe, only the codebook differs, leakage 0:**
```
  head                          acc     cough-recall  breath-reject  cough-prec
  inferredLetter  BEFORE       62.2%       40.1%          84.5%        72.4%
  inferredLetter  AFTER        67.0%       45.8%          88.4%        79.9%   ← all four improve
  classLabel      before/after 57.8→59.2%  42.7→56.8%     73.0→61.7%   61.3→59.7%
  wholeClipLabel  before/after 55.0→54.5%  62.4→63.2%     47.6→45.8%   54.4→53.9%
```
Held-out breathing clips whose dominant phoneme is the respiratory letter S: **712 → 1,227**. The BEFORE
row reproduces 2026-07-12's numbers on a differently-drawn sample (62.2 vs 62.1%), so the baseline is
independently confirmed. **In-domain cost: none** — rebuild CV 79% / dominant-letter 81% / whole-clip 54%
vs the 07-14 baseline's 80 / 81 / 52% (inside the documented k-means variance).

**Still wrong — carry forward:**
- The histogram head got WORSE at rejecting breath (73.0 → 61.7%) and its breathing→**croup** confusion
  grew 414 → 728 clips. The dominant-letter head sends ZERO breathing clips to croup in either run, so
  this is the histogram classifier mapping breath-flavoured phoneme bags onto croup — not the codebook
  putting breath in a cough cluster.
- **Only 14 breathing clips actually trained.** `AUTO_FRAG_CAP = 2000` is a per-auto-label *fragment*
  budget and breathing clips are long (~140 windows each), so 14 clips ate the whole respiratory budget
  and displaced ~24 shorter ESC-50 clips (auto clips 143 → 119). The whole gain above comes from 14
  participants' breath. Next experiment: spread the same budget over many more clips (per-auto-clip
  window cap) — cheap, same harness.

### Second find, same session: the segment-edit weighting was BOTH inert and booby-trapped
Chased down *why* the 2026-07-14 `segedit.weight` A/B came out null. It was not "too few edits to move a
global CV number" (what [[phoneme-atlas-player-todo]] records) — **zero exemplars were ever applied**:
- The only entry in `phoneme_segment_edits.json` is
  `coswara__0HIgO2Eh…__cough-heavy__…__cough0_1470-3035ms` — a harvested sub-clip with no manual comment,
  and `AutoLabel` gives coswara *cough* recordings no label, so `trainLabel` returns null and the clip is
  **not in the training set at all** (`grep -c` over the new `p3_train_ids.txt`: 0 of 1337).
  Therefore `segEditExemplars == 0` in every rebuild the feature has ever had, including both sides of the
  07-14 A/B. The 81% vs 80% gap it reported was pure run-to-run variance with the flag provably inert —
  reproduced here: weight=8 → 80%, weight=1 → 81%, with the exemplar count printed as 0 both times.
- **And the code path it would have taken was broken.** `repeat(segEditWeight - 1) { labelled.add(FV(label, v)) }`
  added N entries sharing ONE `DoubleArray`, and step 2's `znorm` is **in place** over every entry of
  `labelled` — so a weighted exemplar was z-scored N times. Measured with a synthetic eligible exemplar
  (6 windows on a training `voice` clip, weight 8), then restored:
```
  shared array (old):  z-norm check: max|z| = 11,054,878.2   fragments with max|z|>25: 48   ← 6 windows x 8 copies
  v.copyOf() (fixed):  z-norm check: max|z| = 7.0            fragments with max|z|>25: 0
```
  A "human-confirmed exemplar" became a vector ~1.5 million sigma out, which k-means hands its own
  phoneme(s). CV barely moved (6 of 22,814 fragments), so this would never have shown up as a number —
  it would just have quietly degraded the codebook the moment the user added the edits the TODO asks for.
- Fixed (`v.copyOf()`), plus two guards so neither failure can be silent again: a **z-norm sanity line**
  (`max|z|` + count over 25) printed every build, and a **WARNING** when edited clips are not training
  clips or when no override matches its clip's class letter. The production rebuild now prints
  `WARNING 1 of 1 edited clip(s) are NOT training clips`, which is the true state of this repo.
- **Actionable for the user:** a Tier-B edit only trains when (a) its clip has a manual comment or an
  auto-label AND (b) the override's letter equals that clip's own class letter. Edits on unlabelled
  harvested sub-clips do nothing. Re-measuring `segedit.weight` needs edits that satisfy both.

### Third unit: `-Dauto.win=N` — spend the auto fragment budget on many clips (measured TRADE, default OFF)
The "only 14 breathing clips trained" finding above has an obvious fix: take N evenly-strided windows per
AUTO clip instead of all of them (manual clips untouched; the original window index is preserved so Tier-B
overrides still line up). At N=20 the diversity goes exactly where intended — auto clips **119 → 351**,
breathing clips **14 → 101** — for slightly fewer total fragments (22,772 → 21,394). But on the holdout it
is a re-balance, not a win:
```
  head            acc          cough-recall   breath-reject   prec        (off → auto.win=20)
  inferredLetter  67.0 → 63.6%  45.8 → 32.9%   88.4 → 94.6%   79.9 → 86.2%
  classLabel      59.2 → 64.4%  56.8 → 39.5%   61.7 → 89.4%   59.7 → 78.9%
  wholeClipLabel  54.5 → 60.4%  63.2 → 63.4%   45.8 → 57.5%
  ensemble OR     56.4 → 65.2%  83.8 → 78.1%   28.9 → 52.2%   ← the one clear gain
```
Specificity climbs on every head and cough recall falls just as hard; best-single-head accuracy regresses.
Side effects: the small ESC-50 **sneeze** class thins 1,977 → 775 fragments (all auto classes get
subsampled, and sneeze had few clips), whole-clip CV 54 → 48%. **Default 0 = off**, because the mobile
design wants a high-recall grabber with specificity as a tunable post-filter — trading 13pp of recall
inside the codebook is the wrong place to spend it. Live codebook was rebuilt with the knob OFF.

### Measurement-quality note (applies to every CV number in this file)
Five identical rebuilds of the canonical recipe this session gave **classifier CV 79 / 80 / 81 / 75 / 80%**
while **dominant-letter held at 81–82%**. So the histogram-classifier CV swings ~6pp run to run (k-means
init → different purify routing → different classifier); it is a weak instrument and a 1–2pp difference in
it means nothing. Prefer dominant-letter, or the held-out coswara eval, for any A/B. The live codebook is
the last of those runs (CV 80%, dominant-letter 82%, 256 phonemes); the 75% draw was re-run once for the
production artifact, and both numbers are recorded here rather than the better one being presented alone.

**Codebook state:** `data/codebooks/p3_*.json` were REBUILT (backup:
`data/_backup_pre_breathclass_20260929/`). The live desktop codebook now contains breath in class S and
permanently excludes the 5,003 holdout clips from training — keep passing `-Dexclude.ids` on future
rebuilds so that eval stays honest. Restart the desktop app to pick the new codebook up. fatJar rebuilt, jar letter **'J'** (build index 243).

## SESSION 2026-09-25 — autonomous resume-paused-work: vertex-window precision CLOSED + a `"?"`-stamping bug found
First non-no-op run since 07-16 (the prior 18 were audits). State on arrival was the same as always:
D=`1f7de69`, M=`60f7286`, L=`942d9c7`, all clean/up-to-date with origin (fetched), no stashes, zero
java.exe, `adb devices` empty, `phoneme_segment_edits.json` unchanged since 2026-07-10 (238 bytes, 77
days stale), `device_ingest/` still 827 files. **But "no device data" only gates the field-validation
items — it never gated the `vertex-window precision` follow-up in [[phoneme-atlas-player-todo]], which is
pure desktop code with an existing headless harness. 18 audits in a row called that no-op; it wasn't.**

Commit `1a8a59f` (pushed, jar letter 'C' / build index 236):
- New `VertexWindow.kt` — the vertex→decode-window mapping, previously an inline one-liner **duplicated**
  in `PhonemePlayer.autoDetectSquiggles` and `SquiggleDetectCli` (so the "verification harness" was free
  to drift from what the GUI actually did; it now can't).
- **The documented precision issue, fixed**: windows are 180 ms on a 90 ms hop (50% overlap), so a vertex
  normally sits inside TWO windows with centres 90 ms apart, and nearest-centre was deciding on margins as
  thin as **6 ms** (real case: vertex 1302 ms, centres 1260/1350) — far below the precision of a `-b/2a`
  fit over 10 ms ridge frames accepted at R² ≥ 0.2. Now: restrict to windows that actually CONTAIN the
  vertex, rank by centring, break near-ties (30 ms ≈ 3 ridge frames) on **loudness** — the same peak-RMS
  assumption the manual span-relabel default always used. Tie-break is confined to the containing pool; in
  the fallback pool the nearest candidate can be 100+ ms away, where loudest-wins picks on no evidence.
- **The bigger defect found while measuring it**: `"?"` is the codebook's REJECT marker
  (`PhonemeCodebookCli` — no centroid within the cluster radius), not a phoneme; downstream
  dominant-letter inference filters it straight back out. Nearest-centre would select a `"?"` window and
  `setRange()` then overwrote **every real code in the chirp** with it. Since segment edits feed codebook
  retraining via `-Dsegedit.weight`, that was poisoning the retrain input, not just the display.
- **Measured, not asserted** (`:desktop:squiggleDetect` now prints old-vs-new per event + a summary
  count). Over 35 decoded clips / 673 detected events: **303 unchanged, 212 changed away from a `"?"`
  stamp (31% of all events), 34 real→real refinements, 124 all-`"?"` spans declined** (all already
  uniform, so no GUI behaviour change on those). Invariant checked: the new pick is never `"?"`.
  All 6 changes on the 3 documented repro clips were hand-audited individually.
- Mid-review self-correction worth keeping: the first cut also applied the loudness tie-break in the
  fallback pool, which turned a 127-vs-143 ms centre distance into a "tie". That was wrong for the stated
  reason (the 30 ms band is justified by fit jitter near the 90 ms decision boundary, nothing else) and
  was tightened before commit.

**Nothing else changed** — no codebook rebuild was run (that mutates `data/codebooks/*.json`, outside git),
so `phoneme_segment_edits.json` and all decodes are untouched. Re-measuring the `segedit.weight` before/after
still waits on more Tier-B edits, and the device-data items are still gated on the user.

## SESSION 2026-09-20 — autonomous resume-paused-work: no-op (18th consecutive) — all repos clean/pushed, no device connected
No HANDOFF entries for 09-18/09-19 (same skip-when-unchanged pattern). Today: D=`2927328`, M=`60f7286`,
L=`942d9c7`, all clean/up-to-date with origin (fetched), no stashes, zero java.exe, `adb devices` empty,
`phoneme_segment_edits.json` still unchanged since 2026-07-10 (238 bytes, now 72 days stale),
`device_ingest/` still 827 files (newest 07-08 mtime), `data/usb_import/` untouched since 06-18. Same
conclusion as the last 17 audits — no stranded work, no commits besides this entry, nothing actionable
without new device data (see [[phoneme-atlas-player-todo]] / [[on-device-cough-vote]] gating).

## SESSION 2026-09-17 — autonomous resume-paused-work: no-op (17th consecutive) — all repos clean/pushed, no device connected
D=`12f36e0`, M=`60f7286`, L=`942d9c7`, all clean/up-to-date with origin (fetched), no stashes, zero
java.exe, `adb devices` empty, `phoneme_segment_edits.json` still unchanged since 2026-07-10 (238 bytes,
now 69 days stale), `device_ingest/` still 827 files (newest 07-12), nothing new under `data/`. Same
conclusion as the last 16 audits — no stranded work, no commits besides this entry, nothing actionable
without new device data.

## SESSION 2026-09-16 — autonomous resume-paused-work: no-op (16th consecutive) — all repos clean/pushed, no device connected
No HANDOFF entries for 09-05 through 09-15 (11-day gap, same skip-when-unchanged pattern). Today:
D=`79a872d`, M=`60f7286`, L=`942d9c7`, all clean/up-to-date with origin (fetched), no stashes, zero
java.exe, `adb devices` empty, `phoneme_segment_edits.json` still unchanged since 2026-07-10 (238 bytes,
now 68 days stale), nothing new under `data/` or `device_ingest/`, memory dir untouched since 09-04.
(Workspace-root mtime bumped 09-15 with no new child entry — a transient file, nothing to act on.)
Same conclusion as the last 15 audits — no stranded work, no commits besides this entry, nothing
actionable without new device data.

## SESSION 2026-09-04 — autonomous resume-paused-work: no-op (15th consecutive) — all repos clean/pushed, no device connected
D=`f9f958f`, M=`60f7286`, L=`942d9c7`, all clean/up-to-date with origin, zero java.exe, `adb devices`
empty, `phoneme_segment_edits.json` still unchanged since 2026-07-10 (238 bytes, now 56 days stale).
Same conclusion as the last 14 audits — no stranded work, no commits, nothing actionable without new
device data.

## SESSION 2026-08-31 — autonomous resume-paused-work: no-op (14th consecutive) — all repos clean/pushed, no device connected
No HANDOFF entries for 08-14 through 08-30 (17-day gap) — same "skip the entry when nothing changed"
pattern as the 07-25–08-10 gap noted on 08-11; the daily cron is presumed still firing. Today:
D=`6060041`, M=`60f7286`, L=`942d9c7`, all clean/up-to-date with origin, zero java.exe, `adb devices`
empty, `phoneme_segment_edits.json` still unchanged since 2026-07-10 (238 bytes, now 52 days stale).
Re-confirmed [[phoneme-atlas-player-todo]] and [[on-device-cough-vote]] follow-ups remain gated on
field-validation, expensive research, or user preference — no change from the last 13 audits. No
stranded work, no commits.

## SESSION 2026-08-13 — autonomous resume-paused-work: no-op (13th consecutive) — all repos clean/pushed, no device connected
Same as every run since 07-12: D=`df06d9d`, M=`60f7286`, L=`942d9c7`, all clean/pushed, zero java.exe,
`adb devices` empty, `phoneme_segment_edits.json` unchanged since 2026-07-10 (238 bytes, now 34 days
stale). No stranded work, nothing new to act on. No commits.

## SESSION 2026-08-12 — autonomous resume-paused-work: no-op (12th consecutive) — all repos clean/pushed, no device connected
D=`41308d3`, M=`60f7286`, L=`942d9c7`, all clean/up-to-date with origin, zero java.exe, `adb devices`
empty, `phoneme_segment_edits.json` still unchanged since 2026-07-10 (238 bytes, now 33 days stale).
Re-checked `phoneme-atlas-player-todo` and `on-device-cough-vote` follow-ups (a)/(b)/(d) — all still
gated on field-validation, expensive research, or user preference. No stranded work, no commits.

## SESSION 2026-08-11 — autonomous resume-paused-work: no-op (11th consecutive) — all repos clean/pushed, no device connected
No HANDOFF entries exist for 07-25 through 08-10 (18-day gap) even though the daily cron
(`resume-paused-work`, 0209 ET) shows `enabled:true` throughout — consistent with the 07-16 instruction to
stay terse on repeat no-ops, taken to its conclusion (skip the entry entirely when nothing changed), not
evidence the task stopped firing. Today: D=`c0d4c2c`, M=`60f7286`, L=`942d9c7`, all clean/pushed, zero
java.exe, `adb devices` empty, `phoneme_segment_edits.json` still unchanged since 2026-07-10 (238 bytes,
now 32 days stale). Re-checked `phoneme-atlas-player-todo` and `on-device-cough-vote` follow-ups (a)/(b)/(d)
— all still explicitly gated on field-validation, expensive research, or user preference, same as every
prior run since 07-12. No stranded work, no commits.

## SESSION 2026-07-24 — autonomous resume-paused-work: no-op (10th consecutive) — all repos clean/pushed, no device connected
Same as every run since 07-12: D=`7fe2b98`, M=`60f7286`, L=`942d9c7`, all clean/pushed, zero java.exe,
`adb devices` empty, `phoneme_segment_edits.json` unchanged since 2026-07-10 (still 238 bytes). No stranded
work, nothing new to act on. No commits.

## SESSION 2026-07-23 — autonomous resume-paused-work: no-op (9th consecutive) — all repos clean/pushed, no device connected
Same as every run since 07-12: D=`1307263`, M=`60f7286`, L=`942d9c7`, all clean/pushed, zero java.exe,
`adb devices` empty, `phoneme_segment_edits.json` unchanged since 2026-07-10 (still 238 bytes). No stranded
work, nothing new to act on. No commits.

## SESSION 2026-07-22 — autonomous resume-paused-work: no-op (8th consecutive) — all repos clean/pushed, no device connected
Same as every run since 07-12: D=`56d0eb4`, M=`60f7286`, L=`942d9c7`, all clean/pushed, zero java.exe,
`adb devices` empty, `phoneme_segment_edits.json` unchanged since 2026-07-10 (still 238 bytes). No stranded
work, nothing new to act on. No commits.

## SESSION 2026-07-21 — autonomous resume-paused-work: no-op (7th consecutive) — all repos clean/pushed, no device connected
Same as every run since 07-12: D=`999eed4`, M=`60f7286`, L=`942d9c7`, all clean/pushed, zero java.exe,
`adb devices` empty, `phoneme_segment_edits.json` unchanged since 2026-07-10 (still 238 bytes). No stranded
work, nothing new to act on. No commits.

## SESSION 2026-07-17 — autonomous resume-paused-work: no-op (6th consecutive) — all repos clean/pushed, no device connected
Same result as 07-12 through 07-16: D/M/L all clean + fully pushed (D=`aafaa2d`, M=`60f7286`, L=`942d9c7`),
zero java.exe, `adb devices` empty (still no new Ground Truth Review data). Re-checked every open follow-up
across memories/COUGH_ISOLATION.md — all remain gated on either (a) the user collecting more labelled
device data, or (b) explicit user preference (mobile Breath/Snore bucket merge), same as documented
2026-07-12/16. `COUGH_ISOLATION.md`'s two remaining unchecked boxes ("wire CoughGate into a GUI button",
"user-domain override") are the OLD ALLDATA-trained fuser path, superseded by the in-domain `CoughVote`
already shipped to mobile ([[on-device-cough-vote]]) — not picked up as busywork on a deprioritized path.
No commits this run. Per the 07-16 note, future no-op runs should stay this terse unless something changes.

## SESSION 2026-07-16 — autonomous resume-paused-work: found+landed the 2026-07-15 session's stranded commit (5th consecutive no-new-code audit)
The 2026-07-15 session's HANDOFF.md edit (below) was never committed — it was sitting as an uncommitted
working-tree change, i.e. exactly the "crash/resource-exhaustion mid-session" case this task exists to
resume. Verified it was still accurate before landing it: `git status -sb` on all three repos matched the
commits it names exactly (FFTT04D/port_windows `1fb4f9b`, FFTT04M/blue_sky `60f7286`, FFTT04L/main
`942d9c7`, all clean/pushed), `tasklist` showed zero java.exe, `adb devices` was empty (no phone connected,
so still no new Ground Truth Review data since 2026-07-12/14). Committed it as-is (docs-only, no code
changed) rather than rewrite, then re-ran the same follow-up sweep myself independently before appending
this note — same result: `on-device-cough-vote` (a)/(b) still explicitly gated on field-validation/data
that hasn't happened, (d) still an explicit user-preference question, `phoneme-atlas-player-todo` has
nothing open besides "wait for more segment edits to accumulate", FFTT04L untouched since 2026-06-17 with
no HANDOFF gap. **This is now 5 consecutive sessions (07-12 through 07-16) reaching the identical
conclusion: the only remaining lever on the cough-detection research line is the user collecting more
labelled device data via the already-built, already device-tested Ground Truth Review tooling — no
autonomous session can manufacture that. Future scheduled runs should keep checking for a connected device
/ new data rather than re-deriving this conclusion from scratch each time**; if 07-17 onward again finds
zero new data and zero stranded work, a terser one-line log entry is enough — no need to re-justify at
length.

## SESSION 2026-07-15 — autonomous resume-paused-work audit: nothing stranded, no new work started (4th consecutive no-op)
Ran the standing "resume paused work" scheduled task. All three repos unchanged since the 2026-07-14
session: `git status -sb` on FFTT04D/port_windows (`1fb4f9b`), FFTT04M/blue_sky (`60f7286`), FFTT04L/main
(`942d9c7`) all clean, fully pushed, zero commits ahead/behind origin. `tasklist` showed zero java.exe
(no concurrent-build risk). `adb devices` empty — no phone connected, so nothing new was collected via
Ground Truth Review since the last run either.
Re-checked every open follow-up across the tracked memories/docs — all are blocked on the same things the
2026-07-12/13/14 sessions already identified, and none of that has changed:
- `phoneme-atlas-player-todo`: segment-edit retraining validation is DONE (null result, 2026-07-14);
  vertex-window precision was already assessed as not a real bug (2026-07-12) — nothing left to do here.
- `on-device-cough-vote` follow-up (a) (DSP-only vote in the hot real-time capture-time gate): still
  explicitly gated on AutoReject being "field-validated" — no evidence of extended real-world use since
  the one-time Pixel 10 device test on 2026-07-12, so left untouched rather than touch the hot path on a
  guess.
- follow-up (b) (in-domain codebook cough-fraction as a 4th vote): still an "expensive" research task with
  no new labelled data to make it worthwhile right now.
- follow-up (d) (merge Breath/Snore display buckets on mobile): still explicitly conditional on the user's
  own preference — not something an autonomous session should decide unilaterally.
- FFTT04L (main) hasn't been touched since 2026-06-17; its HANDOFF.md is not stale relative to it (no gap).
**Conclusion (same as the last two runs): the only real remaining lever on the main cough-detection
research line is the user actually using the (already device-tested) Ground Truth Review tooling on their
phone to grow the labelled device dataset past its current size — see `cough-detection-architecture` /
`mobile-capture-transfer` memories. No autonomous desktop or mobile session can manufacture that data.
Nothing changed this run; no commits.

## SESSION 2026-07-14 — autonomous resume-paused-work: segment-edit retrain validation DONE (null result); found+fixed a stale "blocked" conclusion
All three repos (D/M/L) clean/pushed at session start, no device connected, no concurrent build. The prior
two sessions (2026-07-12/13) had concluded the "segment-edit retraining validation" follow-up (see
`phoneme_atlas_player_todo.md`) was blocked because `phoneme_segment_edits.json` "doesn't exist on disk" —
**that was wrong**: the real path (`Workspace.repoRoot`-resolved, one level OUT of this repo at
`D:\AndroidProjects\data\codebooks\phoneme_segment_edits.json`) has had real content since 2026-07-10
11:28 (one clip, 12 window overrides). Also found the `-Dsegedit.weight` CLI flag was never wired through
`desktop/build.gradle.kts`'s `phonemeCodebookCli` task (always silently used the hardcoded default 8) —
fixed with a one-line `systemProperty` passthrough, commit `813fb93`, pushed.
Backed up `data/codebooks/*.json` to `data/_backup_pre_segedit_validate_20260714/`, then ran the
documented production rebuild recipe (`-Dhubert.feat -Dcodebook.k=256 -Dpurify.mixed -Dcodebook.only
-PuseOnnxGpu`) twice, varying only `-Dsegedit.weight`: **weight=1 (no boost) → classifier CV 81% (1361
clips); weight=8 (shipped default) → classifier CV 80%.** NULL result — within k-means run-to-run noise,
not a real regression; expected given only 1 of 1361 test clips carries an edit right now. Feature
confirmed working (applies without crashing/dominating), just not yet measurable at n=1 — revisit once
more Tier-B edits accumulate. Full detail + numbers in memory `phoneme-atlas-player-todo`. Final on-disk
codebook state = the weight=8 (default) run's output, matching normal production rebuild behavior.

## SESSION 2026-07-13 — autonomous resume-paused-work: nothing stranded on FFTT04D; picked up a mobile item
All three repos (D/M/L) clean and pushed at session start — no crash/resource-exhaustion fallout to
resume. No device connected, no concurrent build process. The desktop research line remains DEPRIORITIZED
per the 2026-07-12 conclusion (unchanged: `phoneme_segment_edits.json` still doesn't exist on disk, no new
labelled device data). Rather than manufacture desktop busywork, picked up a small, well-scoped, non-device
-testing-gated follow-up from FFTT04M instead: exposed `AutoReject.VOTE_REJECT_THRESHOLD` as a gallery
Tools-spinner setting (blue_sky `045bac8`/`60f7286`). Full detail in FFTT04M's own HANDOFF.md and memory
`on-device-cough-vote`. FFTT04D itself: no code changes this run.

## SESSION 2026-07-12 — autonomous resume-paused-work audit: nothing stranded, no new work started
Ran the standing "resume paused work" scheduled task. Checked all three repos for the failure modes it
exists to catch: `git status -sb` on FFTT04D/M/L all showed **working tree clean, up to date with
origin** (no local unpushed commits on port_windows/blue_sky/main) — nothing was stranded by a crash or
resource exhaustion this time, so no push was needed. `tasklist` showed **zero running java.exe** — no
concurrent-build lock risk (see `scheduled-task-concurrency-lesson` memory), so it was also safe to build
if there had been something to build.
Re-checked the two open items in `phoneme_atlas_player_todo.md`:
- **Segment-edit retraining validation** — still blocked. `data/codebooks/phoneme_segment_edits.json`
  doesn't exist on disk at all (not even `{}`), confirming zero real Tier-B edits exist yet to retrain
  against. This needs the user to add edits via the running desktop app first; nothing to do here without
  fabricating data.
- **Vertex-window precision** — on inspection this isn't actually a fixable bug: decode windows are
  180ms/90ms-hop (50% overlap), so `autoDetectSquiggles`'s nearest-window-center heuristic
  (`PhonemePlayer.kt` ~line 262) is already the principled choice given that granularity — there's no
  better-defined "correct" window for a vertex time that falls in the overlap of two windows. Left as
  documented (occasional off-by-one-window, acceptable), not touched.
Per `cough-detection-architecture` memory, the main research line (breath-FP reduction) is explicitly
DEPRIORITIZED until the labelled device set grows past 1,899 clips — the only real next lever is the
user actually using the (already device-tested, per `mobile-capture-transfer`) Ground Truth Review
tooling on their phone, which no autonomous desktop session can do. Concluded there was no concrete,
non-speculative desktop task to pick up this run rather than manufacture busywork.

## SESSION 2026-07-11 — breath-specificity round 5: transfer-learning + DSP-MLP, BOTH NULL (autonomous resume)
Full detail in memory `cough-detection-architecture` round 5. Round 4 found the coswara-benchmark
linear->MLP breakthrough (44->9 alarms/hr) does NOT transfer in magnitude to real device audio (33.3%
best in-domain FP vs 1.0% coswara) and diagnosed it as data scarcity (1,899 device clips vs 10,716
coswara). This session tried round 4's two remaining secondary next-steps:
- **Transfer learning** (commit `91ff977`): `Mlp.kt` gained `initFrom: Model?` warm-start; `BreathSpecCli`
  saves one final full-data coswara MLP to `data/codebooks/breath_mlp_coswara.json`; `DeviceHubertEvalCli`
  warm-starts device folds from it. **NULL: 37.4% FP (transfer-init) vs 37.2% (from-scratch) — a wash.**
- **DSP nonlinearity** (commit `6563e93`): added DSP-only(MLP) and FUSED(HuBERT-MLP+DSP-MLP) variants.
  **NULL: fused-with-DSP-MLP 33.8% vs fused-with-linear-DSP 33.3% — no compounding gain.**
- **Real bugfix found+fixed** (commit `958f6c5`): `deviceHubertEval`'s gradle task always passed
  `-Ddevice.dir=""` when unset, silently defeating the CLI's own `p3`/`device_ingest` fallback and making
  the FIRST re-run of this session report "0 labelled clips" with no error. Fixed with `.takeIf{isNotBlank()}`.
- All 4 commits green (jars 'l'/'m'(via breathSpec)/'o'/'p'/'q'/'r' across the session), all pushed to
  `port_windows`.

**CONCLUSION: the algorithmic toolkit (hard-neg mining, cascading, linear->MLP, transfer-learning,
DSP-nonlinearity) is now exhausted at the 33.3% in-domain breath-FP floor. Desktop algorithm work on this
line is DEPRIORITIZED until the labelled device set grows past 1,899 clips.** Next real lever: get the
FFTT04M Ground Truth Review tooling (blue_sky `fb6285e`/`5b05870`, built but still NOT device-tested) onto
an actual phone and used to collect more labelled breath/voice/cough data — see `mobile-capture-transfer`
memory. That is a mobile/device-testing task, not something further desktop CLI work can unlock.

## SESSION 2026-07-10 — cough-isolation stacked gate resumed (autonomous scheduled-task run)

Resumed paused work: `COUGH_ISOLATION.md`, `CoughGate.kt`, `CoughGateCli.kt` were sitting UNTRACKED
with no Gradle task wired up (the CLI was fully written but unreachable — the prior session almost
certainly paused right after writing the code, before it could run/validate/commit). Added
`:desktop:coughGate` to `desktop/build.gradle.kts`, built green (`compileKotlin` + `fatJar`, jar 'D'),
then ran the CLI over the full 175,483-segment `cough_harvest`. See `COUGH_ISOLATION.md` and memory
[[cough-isolation-ensemble]] for the eval numbers and the squiggle-join id-space gotcha found while
scoping signal 4 (parent-clip id vs segment sub-span id — needs offset parsing, not a naive CSV join).
Committed + pushed: port_windows `568279e`. FFTT04M/FFTT04L had no local unpushed work this run.

## SESSION 2026-07-06 — cough-harvest → verify → classify → forest → hallmark-phoneme pipeline

Goal: naive-isolate likely coughs from ALLDATA, auto-verify them cheaply, and cross-check classifiers so
manual labelling is minimised. New headless gradle tasks (all `maxHeapSize=3g`, `--no-daemon`; GPU ones need
`-PuseOnnxGpu`). Outputs land under `<repoRoot>/../cough_harvest/` (sibling of the projects, NOT in any repo).

- **`harvestCoughs`** (`HarvestCli`/`CoughIsolator.harvest`) — non-destructive, DSP-only, all cores. Extracts
  each `isLikelyCough` event tightly (>4s skipped, monster-file guard) into buckets by filename metadata:
  `cough_confirmed` (111,027), `cough_found_in_other` (61,140, high-recall/low-precision), `cough_unknown`
  (3,316) + `harvest_manifest.csv`.
- **`verifyHarvest`** (`HarvestVerify`, GPU) — HuBERT whole-clip embedding → `cough_head_ALLDATA.json` P(cough);
  low-P → `_rejected_lowP/`, writes `<bucket>_verified.csv`. found_in_other kept 6,534 @ P≥0.75. **WINDOWS
  MOUNTVOL GOTCHA**: `File.renameTo()` silently returns false ~85% under concurrent load on the G:/D: NVMe
  mount — the tool now scores in parallel then MOVES in a sequential `java.nio.file.Files.move` pass. Never
  trust renameTo's boolean here.
- **`cwtImages`** (`ImageCli`/`ImageBatch`, GPU jcufft) — CWT `.jpg` scalograms over a folder (resumable,
  all cores). `-Dimage.skip=<subdir>` prunes a subtree. `ImageBatch.run` gained an optional `skipDirName`.
- **`harvestClassify`** (`HarvestClassifyCli`, CPU) — trains a linear wavelet-image cough classifier on 30k
  ALLDATA scalograms (81% fit), predicts on all 175k harvest jpgs, joins the head scores, writes
  `harvest_compare.csv`. **BAG-AWARE eval** ("cough" filename = a cough is present SOMEWHERE, not that every
  segment is cough; speech/breath/counting DENY cough → hard per-segment negatives).
- **`forestScore`** (`HarvestForestCli`, CPU) — re-gate through the trained CoughForest (mobile's real gate).
  **NEGATIVE RESULT**: forest over-fires as a POST-segmentation filter (77.9% FP on hard negatives vs head
  13.7% / wavelet 17.5%) because every candidate is already a pre-selected burst; the forest belongs on the
  RAW STREAM (mobile's `CoughDetector`), not on isolated candidates. Keep the head+wavelet 2-way.
- **`coughPhonemes`** (`CoughPhonemeCli`, GPU) — discovers a fresh HuBERT acoustic-unit vocabulary (180/90ms
  windows → HuBERT-768 → k-means K=256) from consensus-labelled segments; ranks units by cough-specificity.
  **~80 of 256 are HALLMARKS** (train precision ≥90%; top ~9 are 100% precise, lift up to 111×, far from all
  non-cough units). Detector "≥1 hallmark unit ⇒ cough" = ~85% precision / ~84% recall on held-out TEST — an
  interpretable, LANGUAGE-AGNOSTIC speech/breath rejector. `-Dcp.export` writes the deployable
  `data/codebooks/cough_hallmark_units.json` (256 centroids + norm + isHallmark flags). NOTE: k-means picks up
  slight run-to-run variation from parallel-embedding row order (sort windows first for bit-reproducibility).
- **`hallmarkDecode`** (`HallmarkDecodeCli`, GPU) — decode all 175k with the exported codebook →
  `harvest_hallmark.csv`, fuse with head+wavelet → `harvest_triage.csv` (final label + confidence tier).

Comparison headline (175,483 segments, from `harvest_compare.csv`): wavelet↔head per-segment agreement 68.8%,
r=0.42 (correlated, NOT interchangeable). Consensus triage: 30.8% both-cough (auto-accept), 38.1% both-not
(auto-reject), 31.2% disagree (manual review). 19,725 confirmed segments both call not-cough = suspected
pre/post-cough phonemes (flagged `suspectPhoneme` in the CSV). GUI: third **Harvest ⇱ window** breakout button
(`Main.kt openHarvestBucket()`) pops a per-bucket chooser, loads NON-recursively (`DatasetLoader.loadFolder(…,
recursive=false)`) so found_in_other shows only kept coughs, not its `_rejected_lowP` subfolder.

## HARDWARE (this desktop, 2026-06-13) + acceleration status
- **GPU: NVIDIA RTX 4060 Ti** (cuFFT path applies) · **CPU: Intel Core Ultra 7 265 (20C)** ·
  **NPU: Intel AI Boost** · iGPU: Intel Graphics.
- **CUDA 12.6 DLLs are installed** at `desktop/native/cuda/` (`cudart64_12.dll`, `cufft64_11.dll`,
  `nvJitLink_120_0.dll`, from the NVIDIA 12.6.3 redist — JCuda dep is 12.6.0). `GpuFft.available()`
  now returns **true** on this box. (The toolkit at v13.0 is the WRONG version for JCuda 12.6 — not used.)
  GpuFft DLL discovery walks up from the jar so the icon/VBS launch finds them with no env var.
- **Measured (warm, 5 s clips):** GPU(serialized) **60.8 ms/clip** vs CPU **162.8 ms/clip** single-thread,
  but ~**8.1 ms/clip** across 20 cores. So one serialized GPU is ~7.5× SLOWER than the 20-core CPU pool
  for short clips — funnelling every clip through the GPU (`useGpu=true` everywhere) would SLOW the build.
- **Fix: HETEROGENEOUS CWT** — `renderImages` runs a clip on the GPU only when a 1-permit semaphore is
  free, else CPU; the GPU's throughput ADDS to the 20 CPU cores (≈+13%) instead of serializing.
  A bigger GPU win would need cross-clip batching / multiple CUDA streams (GpuFft is single-device today).
- ffmpeg audio transcode is CPU/IO-bound (one-per-core, 20 cores) — GPU/NPU don't help there.
  **NPU (AI Boost) is for the future NEURAL tier** (EAT/CNN log-mel via ONNX-Runtime + OpenVINO EP),
  NOT FFT/CWT/transcode — wire it when that model lands.

## SESSION 2026-06-13b — ALLDATA metadata extraction fix + train / UrbanSound8K sources
Fixes a real transfer bug + adds two sources (user is still importing audio; full ALLDATA build runs
tomorrow — code compiles + fatJar builds, metadata rule validated against the real CSVs).
- **Boolean metadata was transferred wrong.** The old merges (`if (v.isNotBlank()) meta[k]=v`) copied
  boolean flags verbatim → e.g. COUGHVID `respiratory_condition=False` on 17,107 rows, Coswara
  `smoker=False`/`smoker=n`. New **`AllDataBuilder.mergeMeta`** (used by COUGHVID, Coswara, and the new
  collectors): a **true-like** field (`true/yes/y`) contributes only its KEY as a qualifier
  (`key=true`); a **false-like** field (`false/no/n`) is OMITTED; anything else is kept as `key=value`.
  Numeric 0/1 are NOT treated as boolean (cough_detected="0.0" is a real probability). This is exactly
  the "reject misleading metadata incl. false-attached" rule.
- **New `collectUrbanSound8K`** — real metadata (metadata/UrbanSound8K.csv keyed by slice_file_name;
  audio/fold1..10/), all classes are non-cough negatives (is_cough=false, sound_type=class).
- **New `collectTrain`** — long-form radio speech (52 × ~25-min mp3) ffmpeg-segmented into 6 s WAV
  chunks (capped 60/episode via `AudioDecoder.segmentToWav`) labelled "mostly speech" negatives.
- ALLDATA→ALLDATA still guarded (excludeDir). `diagnose()` now lists UrbanSound8K + train.
- Residual: 2 Coswara rows have a state name in the `smoker` column (upstream CSV shift) — flagged,
  not auto-repaired.

## SESSION 2026-06-13 — Acoustic Unit Discovery (cough "phoneme" codebook) — BUILT, NOT YET RUN
Workspace is now **D:\AndroidProjects** (fresh clones; datasets still being imported by the user).
Plan agreed: treat each discrete respiratory event-type as an acoustic unit ("phoneme"); desktop does
the hard discovery and exports ONE joint codebook; the M apps load it to keep RESPIRATORY tokens and
reject SPEECH/NOISE (train-on-desktop / infer-on-device, same pattern as cough_forest.txt.gz).
- **New: `AcousticUnitDiscovery.kt`** — decode + `WholeClipFeatures` (14-dim, byte-identical on M, so
  the codebook is portable) → z-score (`CoughSimilarity.standardize`) → **k-means** (k-means++, fixed
  seed 42 = reproducible) → tag each unit's coarse group by labelled-majority + purity + a centroid
  exemplar. Exports `codebook.json` = {feature_names, standardization mean/std, units[{id,group,fine,
  centroid,size,purity,exemplar}]}. Device decode = extract WholeClipFeatures → standardize with these
  stats → nearest centroid → keep if group==RESPIRATORY.
- **New: `RespiratoryTaxonomy.kt`** — metadata→{RESPIRATORY,SPEECH,NOISE,UNKNOWN}+fine. Heuristic &
  extensible (Coswara sound_type, ESC-50 category, CoughDataset1, USB). stridor/wheeze have no public
  data yet → those units won't appear until collected.
- **UI:** "Discover Codebook" button (prompts K, default 64) → runs on the loaded `recordings`,
  writes codebook_NNN.json (persistent dir + increment), reports units/groups/purity.
- **STATUS: compiles + fatJar builds (14 MB). NOT run on data — user is still importing DBs; first
  real discovery run is TOMORROW.** Group-tagging should be label-supervised (it is) to keep keep/
  reject accuracy high; v1 operates per loaded dataset — a "load all sources" sweep is a tomorrow add.
- **Next:** run discovery on the full corpus; then build the M-side codebook decode (replace/augment
  the forest gate with nearest-centroid respiratory tokenization; store token id in cough metadata).


> **This is the desktop repo.** Earlier versions of this file were a copy of the *mobile* app's
> handoff (Nexus 7, APK signing, EQ labels, etc.) — none of that applies here. The authoritative
> desktop docs are [README.md](README.md), [WINDOWS_PORT.md](WINDOWS_PORT.md),
> [ARCHITECTURE.md](ARCHITECTURE.md), and this file.

## What this app is
A Kotlin/JVM **Swing** desktop app (`desktop/` module) that runs the same Tier-1 cough DSP as the
phone, but across all CPU cores, for offline batch analysis and dataset prep. UI = `Main.kt` →
`AnalyzerWindow`. Launch with `CoughAnalyzer.bat` (runs `desktop\build\libs\CoughAnalyzer.jar`).
Build the jar with `gradlew.bat :desktop:fatJar`.

## Build / run conventions
- `gradlew.bat :desktop:compileKotlin` to typecheck; `:desktop:fatJar` to produce the runnable jar;
  `:desktop:run` for dev. **Rebuild the fat jar after code changes** or `CoughAnalyzer.bat` runs
  stale bytecode.
- Java 8 toolchain, dependency-light (gson + commons-compress). No Compose, no Android deps in
  `desktop/`.
- **Kotlin nests block comments**: a `/*` inside a `/** … */` KDoc (e.g. writing a path like
  `audio/*.wav`) opens a nested comment and breaks the file with "Unclosed comment". Avoid `/*`
  (and literal `*/`) inside comments.

## Runtime tool discovery (not bundled)
- **ffmpeg** (`AudioDecoder`): resolved from PATH → winget shim → `Gyan.FFmpeg` package dir.
  Required for WebM/OGG decode and all ALLDATA conversion. v8.1 is installed on this machine.
- **adb** (`UsbImporter`): resolved from `ANDROID_HOME`/`ANDROID_SDK_ROOT`/`LOCALAPPDATA`. Required
  for USB device import.
- **CUDA runtime DLLs** (`GpuFft`, optional GPU CWT): cudart/cufft/nvJitLink loaded from
  `native/cuda/` (gitignored — ~360 MB), env `FFTT04D_CUDA_DIR`, or `CUDA_PATH\bin`. Fetch the
  redistributables without the toolkit via pip wheels:
  `python -m pip install --target native/cuda nvidia-cufft-cu12 nvidia-cuda-runtime-cu12` then move
  the `*/bin/*.dll` up into `native/cuda/`. Missing → `GpuFft.available()` is false and the CWT
  falls back to CPU. Only an NVIDIA driver is otherwise required (no toolkit install).

## Recent work (this session)
- **Directory pickers** replaced the hardcoded `H:\…` dataset paths and the fixed
  `~\FFTT04M_usb_import` destination. Choices persist via Java `Preferences` (node `FFTT04D/dirs`;
  exports use `FFTT04D/export`). First-run defaults fall back to the old fixed paths if present.
- **ALLDATA consolidator** (`AllDataBuilder.kt` + **Build ALLDATA** button): merges the five
  datasets under a sources root into `C:\AndroidStudio\ALLDATA` — every clip → 44.1 kHz mono
  16-bit WAV, all metadata → one `metadata.csv`. See README for the per-source mapping table.
  Parallel (one ffmpeg/core), resumable (existing WAV reused), cancellable (button toggles).
  Verified end-to-end on CoughDataset + ESC-50 and one Coswara date (684 clips, 152 cough /
  532 non-cough), plus resume-reuse and CSV escaping of the JSON column.
- **Filename metadata + analysis images**: output WAV names encode the clip's summary metadata
  (`<source>__<id>__<soundType>__<cough|noncough>__<health>__a<age>__<gender>__<country>.wav`);
  `Row.wav` is set from the final name so CSV rows stay linked. `SpectrogramRenderer.kt` renders,
  beside each WAV, a 512×512 Magma FFT spectrogram (`.png`, size 2048/step 1024, renormalized) and
  a 512×512 Morlet-CWT scalogram (`.jpg`, resampled 20 kHz, level 10, w0 6, no threshold,
  renormalized). The CWT math is ported verbatim from `WaveletActivity.runCwt`; "order" is DWT-only
  and has no effect on Morlet CWT. Build asks yes/no for images (the CWT is the slow part);
  `AllDataBuilder.generateImages` toggles it. Images use the desktop `cough.FFTUtils` (no `:shared`
  dependency). Verified: 512×512 PNG/JPEG output, correct chirp ridge (FFT) and log-frequency CWT
  ridge, trio grouping (wav/png/jpg share base name), and resume skipping existing images.

## Image passes + GPU + Analyze All sources (this session)
- **Image generation is now a separate, resumable second pass** (`ImageBatch.kt`), not part of the
  ALLDATA build. Three buttons over a chosen folder (defaults to the ALLDATA output): **FFT images**
  (PNG), **CWT images (CPU)**, **CWT images (GPU)** — each renders only clips missing that image,
  fans across all cores, is cancellable, and reports device + clips/s. The Build ALLDATA image
  prompt now defaults to **No** (build WAV + metadata only, image later).
- **Optional GPU CWT** (`GpuFft.kt`, JCuda/cuFFT): `SpectrogramRenderer.useGpu` routes the CWT's
  100-scale inverse-FFT bank through cuFFT (batched, persistent plan + device buffer, CPU-side
  multiply/magnitude). Verified correct on a GTX 1660 SUPER, but **transfer-bound**: on a 20-core
  box the simple path is ~1.8× *slower* than CPU (26 MB up + 26 MB down per clip). A real win needs
  on-device multiply+magnitude (NVRTC) — not yet done. The CPU/GPU wavelet buttons exist to measure
  this live. CWT kernels are now cached per padded length (a CPU win independent of GPU).
- **Analyze All** now offers a source picker: loaded list, **ALLDATA folder**, **USB import
  folder**, or both combined (`DatasetLoader.loadFolder`, recursive). The list display caps at 2000
  rows (ALLDATA is ~61k) but the full set is analyzed.

## Cough detector rebuild, cloud meta-analysis, ISOLATE, fixes (this session)
- **New cough/not-cough detector** (replaces the broken median×4 segmenter + rubber-stamp verdict):
  - `WholeClipFeatures.kt` — 14 detection-independent acoustic features over the loudest ~0.7 s window
    (crest, zcr, onset_sharp, env_peak_ratio, active_frac, centroid, flatness, rolloff85, bandwidth,
    hf_ratio, q_ratio, pitch_strength, **syllabic_mod**, **spectral_crest**).
  - `CoughForest.kt` — serializable random forest (gzip resource `cough_forest.txt.gz`, `loadBundled`).
  - `CoughClassifier.kt` — the deployable verdict (features → forest); `thresholdOverride` moves along
    the ROC at runtime.
  - Trained on ALLDATA (cough vs **speech/crying/non-human**; sneezing/breathing/snoring are "don't
    care", excluded). Held-out **AUC 0.92, ~91 % sens / 83 % spec** (sens-leaning threshold 0.48). The
    OLD engine was ~84 % sens / **44 % spec** and missed **95 % of 1-sec clips** (median threshold fails
    when the cough fills the clip). Same model ported into the FFTT04M + FFTT04L mobile cough packages
    (FFT is byte-identical via the shared module). NOTE: the desktop `cough/CoughAnalyzer` segmenter is
    UNCHANGED (still used for the rich per-event features the meta-analysis reads); the forest is a
    separate clip-level verdict. See memory `cough-detection-redesign`.
- **ISOLATE COUGHS** button (`CoughIsolator.kt`): trims each cough WAV in chosen ALLDATA + extras folders
  down to the detected cough span (cuts before/after), overwrites in place under the original name,
  deletes its `.png`/`.jpg`. Non-cough skipped; no-detection clips untouched. `AudioDecoder` gained a
  16-bit-mono WAV writer (`writeWavMono16`).
- **Cloud meta-analysis** (`CloudAnalysis.kt` + **Cloud Match (extras)** button, `CloudMetaAnalyzer.kt`):
  builds a labeled per-recording vector pool from ALLDATA (WholeClipFeatures + 8-value paroxysm block;
  one sound cloud + multi-label qualifiers per recording), then k-NN-matches the user's extras/USB
  recordings → nearest sound cloud + qualifier votes, tagged with cough probability. Writes a report +
  `cloud_match.csv` + `cloud_pca.png` (2D PCA map). Qualifier taxonomy + synonym collapses live in memory
  `meta-analysis-cloud-design`. v1 = acoustic + paroxysm only (image descriptors deferred).
- **GPU image passes are concurrent**: each image button owns its own cancel token (no global flag), so
  CPU + GPU CWT (and FFT) run at once; `SpectrogramRenderer.renderCwtJpg(…, useGpu)` is per-call.
- **Stacked progress bars**: each running task gets its own bar (`TaskProgress`) instead of sharing one.
- **AllDataBuilder auto drill-down**: `findChild` descends through unzip wrappers automatically
  (single-subfolder nesting of any depth/naming — `X/X`, or `public_dataset_v3/coughvid_20211012`) to the
  real dataset content, so Build ALLDATA pointed at a freshly-unzipped root (e.g. `H:\`) finds all five
  datasets. `AllDataBuilder.diagnose(root)` reports resolved paths. (COUGHVID's `public_dataset_v3` may
  lack `metadata_compiled.csv` — copy it from the C:\ `coughvid_20211012` for the expert labels.)
- **Desktop version letter**: `generateVersionLetter` Gradle task stamps a per-build letter (a..z,A..Z)
  into `version.properties`; `BuildInfo` reads it; shown top-right of the title in magenta.

## metadata.csv schema (ALLDATA)
`wav, source, original_id, sound_type, is_cough, health_status, age, gender, country,
cough_detected, metadata_json`
- `is_cough` — cough vs non-cough; Coswara breathing/vowel/counting and ESC-50 non-`coughing`
  categories are the **false** negatives for discrimination training.
- `health_status` — canonical bucket (covid / healthy / symptomatic / recovered / respiratory_* /
  na / unknown); the raw value is always kept in `metadata_json`.
- `metadata_json` — full original metadata, losslessly (one JSON object, CSV-quoted).

## Datasets on this machine (under C:\AndroidStudio)
- `Coswara-Data-dataset-paper-publication` — `YYYYMMDD/` folders, split `*.tar.gz.aa…` archives
  (`<participant>/<sound-type>.wav` + `metadata.json`), `combined_data.csv` (keyed by `id`),
  `csv_labels_legend.json`. This is the *moved/renamed* Coswara (old code expected
  `Coswara-Data-master`); `findChild` matches by prefix so both names work. **2026-11-05: both copies exist
  now; this one is damaged (date 20210406), so the builder prefers `Coswara-Data-master`.**
- `CoughDataset-main/covid` — small, all presumed COVID.
- `coughvid_20211012` — large flat folder; `.webm`/`.ogg`/`.wav` + per-file `.json`;
  `metadata_compiled.csv` keyed by uuid (`status` = healthy/symptomatic/COVID-19).
- `dataset_1sec` — `covid/healthy/lower/obstructive/upper` 1-second clips; folder = label.
- `ESC-50-master` — `audio/*.wav` + `meta/esc50.csv`; only `coughing` is a cough.

## USB import handshake
Phone **Gallery → SHARE → "Offer recordings to desktop (USB)"** writes `fftt_usb_offer.json` to
`/sdcard/Documents/FFTT04M` (fallback `/sdcard/Android/data/com.example.FFTT04M/files`). Desktop
reads the offer over adb, pulls WAV + `.json`/`.txt` sidecars, imports, and pushes
`fftt_usb_ack.json` back. Works without an active offer too (pulls whatever is staged).

## Possible next steps
- COUGHVID is huge (~34k clips); a full ALLDATA build will take a while and a lot of disk — fine,
  but expect it. The build is resumable, so it can be run incrementally.
- ALLDATA is metadata + WAV only; wiring `Analyze All` / `segments.jsonl` to read an ALLDATA folder
  directly (as a dataset source) would close the loop to training.
- Tier-2 model training on the tensor/segments output, then redeploy to Android (still future).

## SESSION 2026-06-13 — desktop performance notes & queued work

### H:\ drive is the bottleneck (being replaced)
The external **H:\** drive is very slow; several observed issues trace to it, not the app:
- **"Cancel ALLDATA build" is sluggish**, especially mid-Coswara: cancel appears to wait for the
  current `.tar` to finish unpacking before stopping, then runs a validity/consistency pass. QUEUED:
  check the cancel flag *per archive entry* (not per archive) and skip the post-cancel pass.
- **Image generation does NOT auto-start after the data build.** Confirmed *intended* that images don't
  compete during the WAV/metadata build (good — keeps the data pass fast). But once `metadata.csv` is
  written, the FFT/CWT image passes currently must be kicked manually. QUEUED: auto-initiate image
  generation after metadata.csv completes; **GPU wavelets by default** to free CPU. **DONE 2026-11-03**
  (`139f970`): build prompt is After build (default) / Inline / No images. Canceling image
  production is also slow. **DONE 2026-11-04** (`62b4981`): Cancel now stops the scan too and ends within one
  clip per worker; images are written atomically (`.part` → rename).
- **FFT / GPU-wavelet passes are slow to *initiate*** while the H: disk sits idle — startup latency
  (likely seek/spin-up), not compute.

### Hardware migration (planned)
User is installing **2× SATA HDDs** to replace H:. Plan: format one, move ALL data directories onto it
(datasets incl. `public_dataset_v3` = COUGHVID, ALLDATA output, USB-import, `H:\train`), then re-run
desktop functions and re-evaluate the perf concerns above (several may simply disappear). If the drives
are fast enough, the working **code** dirs (FFTT04D/M/L) may migrate there too.

### Training negatives for the speech/music FP retrain
- `H:\train` holds **.mp3** files (several hours) for the hard-negative retrain. QUEUED "train-negative"
  button: ingest autonomously, chop into appropriately-sized snippets, train the forest on them as
  negatives **in random order**. Caveat: a **very limited (<20)** number of real coughs may have snuck
  into the audio — tolerate that small label noise. Run AFTER the drive swap (H: too slow). Then
  re-derive threshold, redeploy the model to all 3 apps, drop the 0.65 stopgap override.
  **Re-triaged 2026-11-04**: ingest/chop/train-as-negative is already built (`collectTrain` + `HarvestForestCli`,
  3,120 `train__*` clips in ALLDATA, set now at `D:\AndroidProjects	rain`); only the redeploy + stopgap-drop
  decision remains (user).

### Misc
- `.tar` dedup (QUEUED): open archives only far enough to **list entries** and match, not fully unpack
  (Coswara is `.tar`). **DONE 2026-11-02** (`e501112`): list pass first, extract only missing clips.
- `public_dataset_v3` is NOT a missing dataset — it's COUGHVID's folder name (collectCoughvid aliases
  `public_dataset_v3`/`public_dataset`). A low row count there earlier was just the zip still extracting
  during the scan; re-running Build ALLDATA is idempotent (reuses converted WAVs).
- Results-pane font enlarged 10 → 14pt this session.

## 2026-10-17 resume-paused-work (no-op)
No device connected, all 3 repos clean and in sync with origin, device_ingest still 827 files, phoneme_segment_edits.json unchanged since 07-10. Remaining items are device- or user-gated (M phone test of CoughVote 1e65392; more Tier-B edits). No build, no codebook touched.

## 2026-10-18 resume-paused-work (no-op)
No device connected (adb empty), all 3 repos clean and in sync with origin, device_ingest still 827 files, phoneme_segment_edits.json unchanged since 07-10. Remaining items device/user-gated (M phone test of CoughVote 1e65392; more Tier-B edits). No build, no codebook touched.

## 2026-10-20 resume-paused-work (no-op)
No device attached (adb empty), all 3 repos clean/in sync with origin (D 9f69423, M 1e65392, L 942d9c7), no build running, segment-edit JSON unchanged since 07-10, device_ingest still 827 files. STILL OPEN items remain device-/user-gated (phone test of CoughVote on M; segedit retrain needs eligible Tier-B edits). No build, no codebook touched.

## 2026-10-27 resume-paused-work (no-op)
No device attached (adb empty), all 3 repos clean/in sync with origin (D 94d1325, M 1e65392, L 942d9c7), device_ingest still 827 files, phoneme_segment_edits.json unchanged since 07-10. Open items remain device-/user-gated (phone test of CoughVote on M; segedit retrain needs eligible Tier-B edits). Older "QUEUED" UI items (async cancel of ALLDATA build, auto image-gen after metadata.csv, train-negative button) pre-date the drive migration and were not re-triaged this run — candidate non-device work for a future run. No build, no codebook touched.

## 2026-10-28 resume-paused-work (no-op)
No device attached (`adb devices` empty after daemon start), no java running, all 3 repos clean and in sync with origin (D 4fbb46b, M 1e65392, L 942d9c7), device_ingest still 827 files, phoneme_segment_edits.json unchanged since 07-10. Re-checked the 2026-06-13 QUEUED items above: their premise (H:\ drive too slow) is obsolete since the NVMe move (2026-06-18), so they are not resumed autonomously; they need the user to say whether still wanted (ALLDATA cancel latency, auto image-gen after metadata.csv, train-negative button). No build, no codebook touched.

## 2026-10-29 resume-paused-work — ALLDATA cancel now stops mid-Coswara-archive
No device attached; all 3 repos clean/in sync at start (D d87a7ed, M 1e65392, L 942d9c7). Broke the no-op streak per
the no-op-streak lesson: the 2026-06-13 QUEUED "check the cancel flag per archive entry" item is pure desktop code,
and its value doesn't depend on the old H:\ drive premise (a full date tar is large on any disk).
- `AllDataBuilder.streamTar` now checks `cancelled` per tar entry; `buildCoswara` breaks before queueing a
  cancelled date's partial staging (temp WAVs still wiped with `_tmp_coswara`). metadata.csv is still written on
  cancel on purpose — it records the rows already converted and the build is resumable.
- Build green, jar 'X' (build index 309). **Not runtime-tested** (needs a real ALLDATA build + Cancel click).
- Still QUEUED for the user to re-confirm (not built unasked): auto image-gen after metadata.csv (GPU wavelets
  default), train-negative button, `.tar` dedup by listing entries only. Device-gated: M phone test of CoughVote
  `1e65392`; segedit retrain needs eligible Tier-B edits.

## 2026-10-30 resume-paused-work (no-op)
No device connected; D/M/L all clean and in sync with origin (D `ce00d15`). STILL OPEN items are device- or
user-gated (M phone test of CoughVote `1e65392`; segedit retrain needs eligible Tier-B edits; 3 QUEUED UI items
await user re-confirmation). No build, no codebook touched.

## 2026-10-31 resume-paused-work (no-op)
No device (adb empty), no java/gradle running; D `ec5f37c`, M `1e65392`, L `942d9c7` all clean and in sync with origin.
Re-read STILL OPEN: all device-/user-gated (M phone test of CoughVote; segedit retrain needs Tier-B edits; QUEUED UI items
await user). No build, no codebook touched.

## 2026-11-01 resume-paused-work (no-op)
No device (adb empty); D `477184f`, M `1e65392`, L `942d9c7` all clean and in sync with origin. STILL OPEN items remain
device-/user-gated (M phone test of CoughVote; segedit retrain needs eligible Tier-B edits, JSON unchanged since 07-10;
3 QUEUED UI items await user re-confirmation). No build, no codebook touched.

## 2026-11-02 resume-paused-work — Coswara `.tar` dedup (list first, extract only missing)
No device; all 3 repos clean/in sync at start (D `4bc6694`). No-op streak was 3, so per the no-op-streak lesson the
QUEUED list was re-read: the `.tar` dedup item is pure desktop code like the 10-29 cancel fix.
- `AllDataBuilder.buildCoswara` is now two-pass per date: pass 1 streams the tar reading only `metadata.json` and
  wav entry names (no audio read, no temp writes); jobs are built in the same entry order (so `_2` collision names
  are unchanged), each with a fixed temp path; pass 2 runs ONLY if some output is missing and writes just those wavs.
  `streamTar`'s callback now gets a lazy byte reader. Gzip can't be skipped, so a date with new clips is decompressed twice
  (cheap: ~0.3 s/date here); the common resume case is one decompress and zero temp-disk writes.
- New headless harness `:desktop:allDataBuild -Dalldata.src=<dir> -Dalldata.out=<dir> [-Dalldata.images=true]`
  (images default OFF in the CLI).
- Verified on a scratch source with 2 Coswara dates (20200505, 20200911 junctioned; 270 clips), old code vs new:
  fresh build byte-identical (every WAV + metadata.csv); full resume 1.5 s → 0.9 s; deleting 3 outputs → only those 3
  extracted, metadata.csv identical. Real ALLDATA was NOT touched. Not GUI-clicked.
- D `e501112`, pushed, jar 'd' (build index 315). No codebook touched.
- Still QUEUED for user re-confirmation: auto image-gen after metadata.csv (GPU wavelets default), train-negative button.
  Device-gated: M phone test of CoughVote `1e65392`; segedit retrain needs eligible Tier-B edits.

## 2026-11-03 resume-paused-work — ALLDATA image passes auto-start after metadata.csv
No device; all 3 repos clean/in sync at start (D `33ea544`). Took the last pure-desktop QUEUED item (2026-06-13).
- Build ALLDATA's image prompt is now a 3-way choice: **After build (default)** / Inline per clip / No images.
  "After build" starts the FFT pass and the CWT pass (`CWT_GPU` when `GpuFft.available()`, else `CWT_CPU`)
  once the build finishes **uncancelled** with a metadata.csv; they run concurrently, exactly like clicking the
  image buttons (resumable, each button becomes its Cancel). `onGenerateImages` now delegates to a shared
  `startImagePass(mode, button, folder)` that skips a button already running.
- Build green, D `139f970`, pushed, jar 'e' (build index 316). **Not GUI-clicked** (no user present).
- Still QUEUED: "Canceling image production is also slow" (not investigated); train-negative button (needs the
  `H:	rain` mp3 set + a user decision on redeploying to all 3 apps). Device-gated: M phone test of CoughVote
  `1e65392`; segedit retrain needs eligible Tier-B edits. No codebook touched.

## 2026-11-04 resume-paused-work — image-pass Cancel is now prompt; atomic image writes
No device; all 3 repos clean/in sync at start (D `dc908ba`, M `1e65392`, L `942d9c7`). Took the last 2026-06-13 QUEUED
perf item ("Canceling image production is also slow"), the only remaining pure-desktop one.
- **Diagnosis** (`ImageBatch.run`): (1) the scan phase — `walkTopDown` + a per-WAV `targetFor().isFile` stat over the
  whole tree (ALLDATA = 227k files) — never looked at the cancel flag and showed no progress, so a Cancel clicked there
  did nothing until the walk ended (this was the dominant latency on the old H:\ drive; still seconds on NVMe);
  (2) after cancel the code still `get()`-drained every queued future as a no-op; (3) in-flight renders wrote straight
  to the final PNG/JPG, so a kill mid-write left a truncated image that the resume rule ("target exists") treats as
  done forever — a latent data defect, not just latency.
- **Fix**: scan reports progress every 5000 WAVs and bails on cancel (summary `cancelled=true`, nothing rendered);
  after cancel the untouched futures are `cancel(false)`-dropped and only the ≤1-clip-per-worker in flight are awaited;
  each image is rendered to `<name>.png.part` / `.jpg.part` and atomically renamed into place (`renderAtomically`,
  `ImageBatch.PART_SUFFIX`). GUI unchanged (same `onProgress` contract; `total=0` → indeterminate bar during scan).
- **Headless harness**: `:desktop:cwtImages -Dimage.cancelAfterMs=N` raises the cancel N ms after start and prints
  time-from-cancel-to-return + leftover `.part` count. Measured on scratch copies of ALLDATA coswara WAVs:
  CWT_CPU 378 clips, cancel at 0.92 s → returned **0.11 s** later, 40 rendered, 0 `.part`, resume rendered the rest;
  FFT 300 clips → returned 0.07 s after cancel. (10 "failed" FFT clips were 78-byte header-only WAVs in ALLDATA —
  pre-existing data defect, same `failed` path as before.) Real ALLDATA untouched. **Not GUI-clicked.**
- D `62b4981`, pushed, jar 'i' (build index 320). No codebook touched.
- **Train-negative QUEUED item re-triaged — mostly already done**: `H:	rain` now lives at `D:\AndroidProjects	rain`
  (52 Damon Runyon radio mp3s, 1.3 GB); `AllDataBuilder.collectTrain` (2026-06-13b) already chops them into 6 s
  "mostly speech" negatives (3,120 `train__*` clips present in ALLDATA), `HarvestForestCli` trains with `train` as
  class 0, and the ALLDATA decode measured old-radio speech FA at 0.4 % (2026-10-03). What remains is a USER decision:
  re-derive the capture threshold, redeploy the forest to all 3 apps, and drop the M `PRECISION_THRESHOLD = 0.65`
  stopgap (`MainActivity` sets `CoughClassifier.thresholdOverride` at record start). Not done unasked.
- Remaining: device-gated M phone test of CoughVote `1e65392`; segedit retrain needs eligible Tier-B edits.

## 2026-11-05 resume-paused-work — ALLDATA: 388 empty clips dropped, 22 lost Coswara participants restored
No device; all 3 repos clean/in sync at start (D `4f54d78`, M `1e65392`, L `942d9c7`). Followed up the 11-04 aside about
"78-byte header-only WAVs". Full detail + revert: `data/_alldata_rows_20261105/RESULTS.md`.
- **Empty clips**: 388 Coswara rows (82 cough) pointed at WAVs with no samples. The sources are 44-byte empty WAVs;
  ffmpeg exits 0 and writes 78 bytes, which passed the "> 44 bytes" check. `AudioDecoder.hasSamples` now decides. These
  clips get no row (`Summary.noAudio`), the 78-byte file stays as a "done" marker, and image passes skip them.
- **Damaged source**: `Coswara-Data-dataset-paper-publication/20210406` has a short `.ac` and no `.ad` (interrupted
  unpack, mtime 2026-06-12), which lost 22 participants; the only trace was a progress line. `Coswara-Data-master` is
  complete and now preferred. A damaged archive is a warning and `Summary.damagedArchives`. The tars' `._x.wav` junk is skipped.
- **Corpus**: `metadata.csv` 76,146 → 75,955 rows (−388, +197); 197 WAVs + FFT/CWT images added. Applied by script from a
  verified scratch build, not a full rebuild (see below). Backup `metadata.csv.pre` is in the results folder.
- **Verified** on a scratch build of 3 dates: 1,475 shared clips byte-identical with identical row text; resume converted 0;
  image pass rendered 1,672, skipped 38, failed 0; damaged copy alone reports `damagedArchives=[20210406]`. Not GUI-clicked.
- **Old numbers**: decode-based evals unaffected. `:desktop:coughEval` counted the 82 as misses (Coswara recall up to 1.5%
  low, 0.2% overall). Not re-run.
- D `c58e290`, pushed, jar 's' (build index 330). No codebook, decode or embedding file touched.
- **User decisions**: (1) 14 metadata rows have no WAV but still have images, which matches the grid's delete actions.
  **A full Build ALLDATA would recreate them**; say whether they were deleted on purpose. (2) Delete or re-unpack the damaged
  Coswara copy (left as is).
- Remaining: the 197 new clips need the next ALLDATA decode/embedding run; device-gated M phone test of CoughVote `1e65392`;
  segedit retrain needs eligible Tier-B edits.

## 2026-11-06 resume-paused-work — restored clips decoded and embedded; coughEval re-run
No device; all 3 repos clean/in sync at start (D `5c1d0ac`, M `1e65392`, L `942d9c7`). Closed the 11-05 leftover. Detail + revert: `data/_alldata_gapfill_20261106/RESULTS.md`.
- **Gap**: of 250 rows with no decode, 197 were the restored clips. The other 39 are outside the decoder's <100 ms / >45 s limits and will never decode; 14 have no WAV.
- **Filled additively**: `ALLDATA_decoded.json` 75,705 → 75,902, `clipemb_ALLDATA.bin` 75,742 → 75,939, `cough_wholeclip.csv` 75,744 → 75,941. Existing records and vectors unchanged; backups in the results folder. Restart a running desktop app to see them.
- **HuBERT ran on CPU** because a `llama-server` held 7.7 of 8 GB VRAM (left alone). 40 control clips vs the GPU decode: 99.95% of windows identical, same call on 40/40.
- **coughEval re-run** (first since the row fix): 0 shared rows differ. Fuser@.7 stays 74% / 7.6%. Coswara fuser@.7 recall 89.88 → 90.51, or 91.26 excluding the 197, confirming the 11-05 estimate. The harvest never saw the 197, so segment methods count their 44 coughs as misses; use the "without the 197" column for those.
- **New switch**: `:desktop:unsupervisedCluster -Dcluster.corpus=ALLDATA -Dcluster.embedOnly=true` fills the embedding cache and stops, leaving `cluster_<corpus>.*` alone. jar 'z' (337). No codebook file touched (md5-checked).
- **Remaining**: device-gated M phone test of CoughVote `1e65392`; segedit retrain needs eligible Tier-B edits; user decisions from 11-05 (the 14 WAVs, the damaged Coswara copy) and 11-04 (redeploy the forest, drop M's 0.65 stopgap).

## 2026-11-07 resume-paused-work — SoftmaxLR never converged on HuBERT; fixed
No device; all 3 repos clean/in sync at start (D `f2ab0d6`, M `1e65392`, L `942d9c7`). Took the "`SoftmaxLR` NOT audited" note left by the 10-05 impulse veto. Detail + revert: `data/_softmax_audit_20261107/RESULTS.md`.
- **Defect**: fixed step 0.5 is stable only for λmax < ~7; z-scored HuBERT has 93–160. Coswara objective bounced 0.30–0.72 against a true minimum of 0.096, with about 72% of predictions saturated.
- **Fix (`48cc8ce`, jar 'C', 340)**: above the limit, Nesterov at step 1/L on the same objective; below it, the old loop unchanged. VOTE LR 5.2, DSP-only 27.7 and FUSED 2.6 reproduce to the digit. `deviceHubertEval` LINEAR 5.9 → 4.3.
- **FP @90% recall, fixed → converged**: device day folds 11.4 → 5.3 (MLP 4.9–6.2); coswara cough vs breath 3.2 → 1.2 (MLP 1.0–1.2; 07-10 log said linear 4.9); specialist on participant folds 5.1 → 0.6.
- **So the 07-10 "linear-capacity ceiling" was mostly an optimizer artifact.** Older 768-d linear numbers are pessimistic.
- **Retrained, backed up**: `cough_specialist.*`, `cough_clipgate.*`. Clip gate thr .7: 79.7 / 4.8 → 81.8 / 4.4; breathing-deep FP 12.1 → 8.9; `dataset_1sec` recall 72.3 → 84.8. ESC-50 FP 10.8 → 13.4 and UrbanSound8K 4.3 → 5.2 got worse.
- **Untouched**: phone models (`cough_vote` is 7-d, `device_cough_head` is `Mlp`; md5s unchanged), phoneme codebook.
- **Found**: M's `CoughVerifier` has no callers, so its `cough_head.json` asset is unused.
- **Remaining**: `cough_head_ALLDATA.json` retrain (may need GPU; `pHead`/fuser depend on it); `Mlp.kt` fixed step not audited; user decision on a linear device head; plus everything listed under 11-06.

## 2026-11-12 resume-paused-work — cough_head_ALLDATA retrained (converged) + full cascade refit
No device; all 3 repos clean/in sync at start (D `97279e3`, M `1e65392`, L `942d9c7`). Took the head-retrain chain left open on 11-07/11-11 (GPU free). Detail + revert: `data/_head_retrain_20261112/RESULTS.md`. D `e43625a` + this docs commit, jar 'S'.
- **Head**: `unsupervisedCluster -Dcluster.segbinary -Dseg.max=3000` (8,634 segs). CV 81.6 → 88.9%; unseen device AUC 0.808 → 0.862, FP@90 56.1 → 45.1, saturation 42 → 0%.
- **New `verifyHarvest -Dverify.scoreOnly=true`** + per-bucket embedding cache `data/codebooks/harvestemb_<bucket>.bin` (~560 MB): rescored all 175,483 segments, moved nothing. Next head retrain = CPU-only rescore.
- **Cascade** (baseline reproduced old files byte-for-byte first): `patch_compare.py` swaps only pHead-derived columns; refit `coughGate`, `clipGate`, rerun `coughEval`. coughEval fuser≥.8 68.4/5.0 → 69.9/4.8; fuser≥.7 J +66.3 → +67.7; clip gate @.7 81.8/4.4 → 82.0/4.0. Segment-level breathing FP got worse (fuser≥.7 deep 24 → 28%) but the clip gate absorbs it.
- **Remaining**: ~~`cough_vote.json` was trained with the old head's headP~~ (wrong, see 2026-11-13); found_in_other kept/rejected folders still reflect the old head; device-gated M phone test of `1e65392`; user decisions (linear device head, 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap).

## 2026-11-11 resume-paused-work — Mlp.kt fixed step audited: not a defect
No device; all 3 repos clean/in sync at start (D `5b489c8`, M `1e65392`, L `942d9c7`). Took the "`Mlp.kt` fixed step not audited" item left on 11-07. Detail: `data/_mlp_audit_20261111/RESULTS.md`.
- **Result**: lr 0.1 descends monotonically on device (1,354) and coswara cough-vs-breath (10,803); no bouncing like the old `SoftmaxLR`. The ~50% saturation comes from fitting the training set, and more optimisation raises it with no held-out gain.
- **FP @90% recall**: shipped 4.9-6.2 on device day folds across seeds, Adam 4.6-5.0 (inside seed noise); coswara 0.9-1.2 for everything. **No code change**, no build, no codebook or model file touched.
- MLP numbers since 07-10 stand. On HuBERT a converged linear head ≈ the MLP, so the linear device head stays a user call.
- **GPU now free** (1.1 of 8 GB used; the `llama-server` is gone), which unblocks the `cough_head_ALLDATA.json` retrain. Not started: it sets off a chain of retrains (rescore harvest `pHead`, refit the CoughGate fuser, retrain the clip gate, re-run coughEval) and rewrites several data files that are not in git. Do it as its own run, backing up `cough_head_ALLDATA.json`, `segemb_ALLDATA.bin`, `cough_harvest/*.csv` and `cough_fuser*` first.
- **Remaining**: the head retrain chain above; device-gated M phone test of CoughVote `1e65392`; segedit retrain needs eligible Tier-B edits; user decisions (linear device head, the 14 WAVs, the damaged Coswara copy, redeploy the forest / drop M's 0.65 stopgap).

## 2026-11-13 resume-paused-work — "vote needs retrain for new head" item was wrong (docs only)
No device; all 3 repos clean/in sync at start (D `e82c7e4`, M `1e65392`, L `942d9c7`), nothing to push. Checked the 11-12 open item
before acting on it. In `DeviceCoughGateCli.kt` the fuser vector `vec()` takes `headP` from `devHeadOOF` (the in-domain device MLP,
saved as `device_cough_head.json`); the `cough_head_ALLDATA.json` score (`Row.headP`) is used only for the
`cough_head (ALLDATA/OOD)` report line. M's `CoughVote` loads `device_cough_head.json`. **So no shipped phone model depends on the
ALLDATA head and the 11-12 retrain does not call for a `cough_vote.json` retrain.** Corrected in the 11-12 entry,
`data/_head_retrain_20261112/RESULTS.md` and memory. No build, no codebook or model file touched.
- **Remaining** (all gated): M phone test of CoughVote `1e65392`; found_in_other kept/rejected folders still reflect the old head @.75
  (re-move changes GUI buckets, user); segedit retrain needs Tier-B edits; user decisions (linear device head, the 14 WAVs, damaged
  Coswara copy, forest redeploy / M 0.65 stopgap).

## 2026-11-14 resume-paused-work — 768-d linear research numbers re-logged after the SoftmaxLR fix
No device; all 3 repos clean/in sync at start (D `9d7c953`, M `1e65392`, L `942d9c7`), nothing to push. Took the 11-07 "old linear numbers
not re-logged" item (the only non-gated one). Detail: `data/_linear_relog_20261114/RESULTS.md`. CPU only, no code change, no jar.
- **coughVsExp** (coswara cough vs breath, 5-fold): HuBERT 90.9 → **96.5%**, FUSED 91.6 → **96.6%**; thr .7 88/94 → **95.5 / 97.4** recall/reject.
- **breathSpec** (breath FP @90% recall → alarms/hr at 15/min): baseline 4.9% / 43.9 → **1.2% / 10.7**; best single 3.6 / 32.4 → **0.9 / 7.7**;
  cascade 2.7 / 24.0 → **0.5% / 4.2** (end-to-end recall 81.6). HuBERT MLP = linear (1.2 / 10.5); the trainer now feeds the cascade the linear variant.
- DSP-only rows moved ≤0.2 pp although the set grew 10,716 → 10,803 (11-05 restore), so the HuBERT gain is the optimizer. The 07-10 "breath wall"
  was mostly the non-converging fit. inspiration*/respiratoryPhase are DSP-only and were not re-run.
- `breathSpec` rewrites `data/codebooks/breath_mlp_coswara.json`; backed up and **restored** (all codebook md5s identical before/after).
- **Remaining** (all gated): M phone test of CoughVote `1e65392`; found_in_other folders still reflect the old head; segedit retrain needs Tier-B
  edits; user decisions (linear device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap).

## 2026-11-15 resume-paused-work: no new work available; stale COUGH_ISOLATION checkboxes updated (docs only)
No device; all 3 repos clean/in sync at start (D `1647933`, M `1e65392`, L `942d9c7`), nothing to push. `phoneme_segment_edits.json` still
07-10 11:28, `device_ingest/` 827 files. Per the no-op-streak lesson, looked for open items outside HANDOFF:
- Checked the other `SoftmaxLR` callers for the 11-07 convergence bug. `HistogramClassifier` uses letter fractions (λmax ≤ 1). `WholeClipClassifier` is 14-d, and
  `train` now switches to Nesterov by itself above the limit. `UnsupervisedCluster` heads were retrained 11-12. `ImpulseVeto` has its own 1/L step. Nothing stale.
- `COUGH_ISOLATION.md` had 4 unchecked July boxes. Annotated them: device eval DONE (10-07); user-domain override and mobile clip gate replaced by
  `CoughVote`; GUI clip-gate display NOT built, because `cough_clipgate.csv` pClip comes from a model trained on all clips (in-sample, adds nothing
  over ALLDATA labels; would need out-of-fold scores first). Stage-B/raw-stream gating = HANDOFF's capture-time gate (waits on the phone test).
- No build, no codebook/model file touched.
- **Remaining** (all gated, unchanged): M phone test of CoughVote `1e65392`; found_in_other folders still reflect the old head; segedit retrain needs
  Tier-B edits; user decisions (linear device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap).

## 2026-11-24 resume-paused-work — clip gate out-of-fold scores saved + shown in the grid tooltip
No device; all 3 repos clean/in sync at start (D `ebd6c4a`, M `1e65392`, L `942d9c7`), nothing to push. Took the one non-gated item: the
GUI clip-gate display that 11-15 left unbuilt because `pClip` was in-sample. Detail + revert: `data/_clipgate_oof_20261124/RESULTS.md`. jar 'X' (361).
- `ClipGateCli` already computed 5-fold OOF predictions for its sweep and threw them away; now appended as `pClipOOF` to
  `cough_harvest/cough_clipgate.csv` (old columns byte-identical). New `ClipGateScores` loader; grid tooltip line `clip gate 0.xx → cough (thr 0.7)`.
- Re-ran `:desktop:clipGate`: sweep identical to 11-12 (thr .7: 82.0 / 4.0); `cough_clipgate.json` + all codebook md5s unchanged. Backups in the results folder.
- **Finding:** in-sample `pClip` ≈ OOF (mean gap 0.001, 60/75,941 verdicts flip at .5). The 14-d linear fuser doesn't overfit; the honest caveat
  is that folds are by row index, not participant.
- **Not verified:** tooltip not clicked in the GUI; loader not runtime-tested (Java 8, no jshell). Restart a running desktop app to see it.
- **Remaining** (all gated, unchanged): M phone test of CoughVote `1e65392`; capture-time gate; found_in_other folders still reflect the old head;
  segedit retrain needs Tier-B edits; user decisions (linear device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap).

## 2026-11-25 resume-paused-work — clip gate participant-grouped CV: no leak at the fuser layer
No device; all 3 repos clean/in sync at start (D `8f82de2`, M `1e65392`, L `942d9c7`), nothing to push. Took the 11-24 caveat (OOF folds by row
index, not participant). Detail: `data/_clipgate_participant_20261125/RESULTS.md`. jar 'a' (364).
- New `-Dclip.folds=participant` on `:desktop:clipGate`: folds grouped by ALLDATA `original_id` (Coswara participant, COUGHVID uuid, chunk ids with
  `_N` stripped, UrbanSound8K fsID, ESC-50 clip id; 41,632 groups). Measurement only — saves nothing; default run unchanged; clip-gate json/csv md5-identical.
- **Result:** every number within ±0.2 pp of the row-index run; thr .7 = 82.0 / 4.0 in both. The deploy point holds participant-held-out for the fuser.
- **Still open caveat:** upstream input models (ALLDATA head, wavelet, forest, segment fuser) were trained on overlapping clips; only `spec_cough` is OOF.
- **Remaining** (all gated, unchanged): M phone test of CoughVote `1e65392`; capture-time gate; found_in_other folders still reflect the old head;
  segedit retrain needs Tier-B edits; tooltip not GUI-clicked; user decisions (linear device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap).

## 2026-11-26 resume-paused-work — clip gate upstream-leak ablation: leak can inflate thr .7 by at most ~7 pp recall / 2 pp FP
No device; all 3 repos clean/in sync at start (D `c0d5c90`, M `1e65392`, L `942d9c7`), nothing to push. Took the 11-25 "still open caveat"
(upstream inputs trained on overlapping clips). Detail: `data/_clipgate_ablation_20261126/RESULTS.md`. jar 'f' (369).
- New `-Dclip.drop=name,...` on `:desktop:clipGate`: refit without those FEATURES. Measurement only — saves nothing; clip-gate json/csv md5-identical.
- **Result (participant folds, thr .7 rec/FP):** full 82.0/4.0 · no-head 81.0/4.6 · no-forest 76.6/4.1 · leak-free (DSP+hallmark+spec_cough OOF) 74.6/6.0.
  Leakage bound: ≤7.4 pp recall, ≤2.0 pp FP. Coswara unaffected (leak-free even better on breathing FP); gap is COUGHVID/dataset_1sec recall and
  ESC-50/UrbanSound8K FP, i.e. the forest's training sources. Forest carries most of it.
- **Next if wanted:** participant-folded OOF refit of CoughForest (then the ALLDATA head) to replace the bound with a point estimate. `seg_hall` is codebook-derived, so "leak-free" is leak-reduced.
- **Remaining** (gated, unchanged): M phone test of CoughVote `1e65392`; capture-time gate; found_in_other folders; segedit retrain needs Tier-B edits;
  tooltip not GUI-clicked; user decisions (linear device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap).

## 2026-11-27 resume-paused-work — participant-folded OOF forest: upstream leak at thr .7 is ~1 pp, not ≤7
No device; all 3 repos clean/in sync at start (D `ae69ec5`, M `1e65392`, L `942d9c7`), nothing to push. Took the 11-26 "next if wanted"
(OOF refit of CoughForest). Detail: `data/_forest_oof_20261127/RESULTS.md`. jar 'k' (374).
- New `:desktop:forestOof` (`ForestOofCli`, measurement only): refits a bundled-shape CoughForest on ALLDATA with the SAME participant folds as
  `clipGate -Dclip.folds=participant`, writes OOF P(cough) to the results folder. New `-Dclip.forestOof=<csv>` on `:desktop:clipGate` swaps it
  in for `wc_forest`; saves nothing (clip-gate json/csv md5 unchanged).
- **OOF forest alone beats the bundled one** on ALLDATA (thr .7: 80.0/9.9 vs 77.3/12.3). The bundled forest was not fit on most of ALLDATA
  (Urban8K FP 34.7%, train 41.5%), so its leak was small.
- **Gate, thr .7 rec/FP:** shipped 82.0/4.0 · OOF forest all-14 82.9/4.4 · leak-reduced (OOF forest + DSP + hallmark + spec_cough, no
  head/wav/fused/segforest) **81.3/5.2**. That replaces the 11-26 bound (74.6/6.0) with a point estimate: leak ≈ 0.7 pp recall / 1.2 pp FP. The
  remaining gap is ESC-50 FP (head/wavelet's share). The deploy point holds.
- Not done: participant-OOF refit of the ALLDATA HuBERT head (GPU; would close the last ~1 pp; low value now).
- **Remaining** (gated, unchanged): M phone test of CoughVote `1e65392`; capture-time gate; found_in_other folders; segedit retrain needs Tier-B
  edits; tooltip not GUI-clicked; user decisions (linear device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap —
  new input: an ALLDATA-trained forest measures better than the bundled one OOF).

## 2026-11-28 resume-paused-work — participant-OOF HuBERT head: head leak at the gate is ~0.1 pp; honest deploy point ≈ 82.5/4.5
No device; all 3 repos clean/in sync at start (D `7eb7cbb`, M `1e65392`, L `942d9c7`), nothing to push. Took the 11-27 "not done" item
(participant-OOF refit of the ALLDATA HuBERT head). It needed no GPU because it uses the cached `segemb_ALLDATA.bin` + `harvestemb_*.bin`.
Detail: `data/_head_oof_20261128/RESULTS.md`. jar 'q' (380).
- New `:desktop:headOof` (`HeadOofCli`, CPU, measurement only). It refits the 768→2 head per participant fold on 11,086 cached
  segments and scores all 175,483 harvest segments out-of-fold. It writes `head_oof.csv` (per-clip max). New
  `-Dclip.headOof=<csv>` / `-Dclip.headOofCol=` on `:desktop:clipGate` swaps it in for `seg_maxHead` and saves nothing (md5s unchanged).
- **Gate thr .7 rec/FP:** leak-reduced with OOF head 82.5/4.5, with shipped head 82.6/4.4 → head leak ≈ 0.1 pp. The head is real signal (+1.2 rec /
  −0.7 FP over the 11-27 head-less 81.3/5.2). Wavelet/fused/segforest add nothing honest. **Honest deploy point ≈ 82.5/4.5 vs reported
  82.0/4.0.** The upstream-leak question is now closed; the deploy rule holds.
- **Remaining** (gated, unchanged): M phone test of CoughVote `1e65392`; capture-time gate; found_in_other folders; segedit retrain needs Tier-B
  edits; tooltip not GUI-clicked; user decisions (linear device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap).
  Optional simplification: a deployable gate without the wavelet input would lose nothing measurable.

## 2026-11-29 resume-paused-work — found_in_other kept/rejected folders re-sorted with the retrained head
No device; all 3 repos clean/in sync at start (D `df42418`, M `1e65392`, L `942d9c7`), nothing to push. Took the one long-listed non-device item:
"found_in_other folders still reflect the old head". Detail + revert: `../cough_harvest/_resort_found_in_other_20261129/RESULTS.md` (outside git).
- Re-sorted `cough_harvest/cough_found_in_other/` vs `_rejected_lowP/` from the 11-12 rescored `cough_found_in_other_verified.csv` at the same
  P≥0.75. No GPU, no re-score, no build, no codebook touched. Kept **6,534 → 3,427** (3,481 demoted, 374 restored). Each WAV moved with its CWT `.jpg`
  (0 failures, 1:1 stems). Biggest cuts: counting speech 2,297→764, Urban8K 224→72; breathing cut least (known head weakness).
- No per-segment truth for found_in_other, so this is consistency with the better-validated head, not a measured precision gain. Undo = `revert.sh`.
- The GUI Harvest ⇱ window lists folders at open, so a running desktop app needs that window reopened.
- **Remaining** (gated): M phone test of CoughVote `1e65392`; capture-time gate; segedit retrain needs Tier-B edits; tooltip not GUI-clicked;
  user decisions (linear device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap). Optional: wavelet-free deployable gate.

## 2026-11-30 resume-paused-work — nothing autonomously actionable; no build, no data touched
No device (adb empty); `device_ingest/` still 827 files (newest 07-08); `phoneme_segment_edits.json` unchanged (1 clip / 12 windows, 07-10).
All 3 repos clean and in sync at start (D `928e6df`, M `1e65392`, L `942d9c7`), nothing to push. No Java/Gradle running.
Re-read every remaining item:
- M phone test of CoughVote `1e65392` → needs the user + a phone.
- Capture-time gate → waits on that phone test (AutoReject field validation).
- Segedit retrain re-measurement → needs more Tier-B edits (still 1 clip).
- Clip-gate tooltip GUI click → needs a person at the desktop app.
- User decisions (linear device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap).
- Optional wavelet-free deployable gate: **deliberately not built.** `cough_clipgate.json` has no runtime consumer (the grid reads only
  `pClipOOF` from `cough_clipgate.csv` via `ClipGateScores`), so a second model file would have nothing to deploy to. Build it together
  with the capture-time gate. The leak-reduced feature set for it is in `data/_head_oof_20261128/RESULTS.md` (thr .7 ≈ 82.5/4.5).
Highest-leverage unblocker remains the user's: phone test of M `1e65392` and more labelled device clips (breath/voice negatives).

## 2026-12-01 resume-paused-work — nothing autonomously actionable; no build, no data touched
No device (adb empty); `device_ingest/` still 827 files (newest 07-08); `data/codebooks/phoneme_segment_edits.json` unchanged (07-10).
All 3 repos clean and in sync at start (D `4f83809`, M `1e65392`, L `942d9c7`), nothing to push. No Java/Gradle running.
Per the no-op-streak lesson, re-read the open lists in HANDOFF, COUGH_ISOLATION.md and memory (cough-isolation-ensemble, phoneme-atlas-player-todo):
- Raw-stream re-harvest / capture-time gate (COUGH_ISOLATION `[ ]` Stage-B item) is technically desktop-only, but HANDOFF's "Open next" makes it a
  **user decision** ("decide whether the capture-time gate or the display merge is wanted") after the phone test. Not started autonomously.
- Everything else unchanged: M phone test of CoughVote `1e65392`; segedit retrain needs Tier-B edits; clip-gate tooltip not GUI-clicked;
  user decisions (linear device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap).
Highest-leverage unblocker remains the user's: phone test of M `1e65392`, then the capture-time-gate go/no-go.

## 2026-12-02 resume-paused-work — nothing autonomously actionable (3rd no-op in a row); no build, no data touched
No device (adb empty); `device_ingest/` still 827 files; `data/codebooks/phoneme_segment_edits.json` unchanged (07-10).
All 3 repos clean and in sync at start (D `3b32902`, M `1e65392`, L `942d9c7`), nothing to push. No Java/Gradle running.
Per the no-op-streak lesson (streak now 3), re-checked each open item for *what* blocks it: COUGH_ISOLATION has only the
capture-time-gate `[ ]` (user go/no-go after the phone test) and the superseded `[~]` user-domain override; HANDOFF's remaining
items are the M phone test of `1e65392`, Tier-B segment edits, the clip-gate tooltip GUI click, and the listed user decisions.
None is blocked on "nothing". Suggestion for the user: pause this schedule until the phone test happens, or give the go/no-go on the
capture-time gate so a run has desktop work to do.

## 2026-12-03 resume-paused-work — nothing autonomously actionable (4th no-op in a row); no build, no data touched
No device (adb empty); `device_ingest/` still 827 files (newest 07-08); `data/codebooks/phoneme_segment_edits.json` unchanged (07-10;
note it lives at `D:\AndroidProjects\data\codebooks\`, not under FFTT04D). All 3 repos clean and in sync at start (D `f2bf0f9`,
M `1e65392`, L `942d9c7`), nothing to push. No Java/Gradle running. Re-checked the 12-02 list item by item; nothing changed and every
item is still blocked on the phone test, Tier-B edits, a person at the GUI, or a user decision. The clip-gate tooltip GUI check was not
attempted via computer use (needs an interactive access grant). **Recommendation stands: pause this schedule** until the M phone test of
`1e65392` happens, or give the capture-time-gate go/no-go so a run has desktop work to do.

## 2026-12-04 resume-paused-work — nothing autonomously actionable (5th no-op in a row); no build, no data touched
State identical to 12-03: adb empty, `device_ingest/` 827 files, `phoneme_segment_edits.json` unchanged (07-10), all 3 repos clean and in
sync at start (D `85a5410`, M `1e65392`, L `942d9c7`), no Java/Gradle running. New check this run: the phone test is NOT blocked on a build —
`FFTT04M/FFTT04M_20261007_021435.apk` matches M HEAD `1e65392`, ready for `adb install -r`. Every open item is still gated on the phone test,
Tier-B edits, a person at the GUI, or a user decision. **Recommendation stands: pause this schedule** until the phone test happens.

## 2026-12-05 resume-paused-work — nothing autonomously actionable (6th no-op in a row); no build, no data touched
State identical to 12-04: adb empty, `device_ingest/` 827 files (newest 07-08), `phoneme_segment_edits.json` unchanged (07-10), all 3 repos
clean and in sync at start (D `67a9f79`, M `1e65392`, L `942d9c7`), no Java/Gradle running, no new `data/` output since 11-28.
New check this run (no-op-streak lesson): grepped every FFTT04D *.md for unchecked items. Besides COUGH_ISOLATION's capture-time-gate `[ ]`
(user go/no-go), the only hit was `agents.md` "Known issue — TODO: shorten EQ labels to the numeric part". **Triaged, not changed:** its premise
(`wrap_content` labels clipping at ~360 dp) is stale — in M/L/D `activity_main.xml` + `activity_viewer.xml` (port + land) the labels are now
`0dp` weighted-height TextViews with `maxLines="2"` at 10sp/8sp, so clipping is no longer implied by the layout. Whether anything still clips
is a visual check on a narrow phone; dropping "Hz" is a UI preference. Left for the user with the phone test.
**Recommendation stands: pause this schedule** until the M phone test of `1e65392` (APK `FFTT04M/FFTT04M_20261007_021435.apk`) happens.

## 2026-12-06 resume-paused-work — nothing autonomously actionable (7th no-op in a row); no build, no data touched
State identical to 12-05: adb empty, `device_ingest/` 827 files, `phoneme_segment_edits.json` unchanged (07-10), all 3 repos clean and in
sync at start (D `66977ec`, M `1e65392`, L `942d9c7`), no Java/Gradle running, no new `data/` output. Every open item is still gated on the
M phone test of `1e65392` (APK `FFTT04M/FFTT04M_20261007_021435.apk` ready), Tier-B edits, a person at the GUI, or a user decision.
**Recommendation stands: pause this schedule** until the phone test happens or the capture-time-gate go/no-go is given.

## 2026-12-07 resume-paused-work — 8th run with nothing gated work could unblock; one stale checklist triaged (docs only)
State identical to 12-06: adb empty, `device_ingest/` 827 files, `phoneme_segment_edits.json` unchanged (07-10), all 3 repos clean and in
sync at start (D `c1b6153`, M `1e65392`, L `942d9c7`), no Java/Gradle running. No build, no codebook/JSON touched.
New check (no-op-streak lesson): grepped M/L *.md for unchecked boxes. Found `FFTT04L/THREE_PROJECT_SETUP.md` (2026-06-10) with 6 open `[ ]`.
All stale: taskbar pin done, desktop DSP superseded by `ParallelCoughAnalyzer`, device/dataset testing long done. One real discrepancy:
the L icon shipped (L `267564b`) as cyan-outer/magenta-inner, while that list specified magenta-outer/cyan-inner — left as is (user's call),
noted in the file with where to swap. Annotated in an L docs commit.
**Recommendation stands: pause this schedule** until the M phone test of `1e65392` (APK `FFTT04M/FFTT04M_20261007_021435.apk`) happens,
or give the capture-time-gate go/no-go.

## 2026-12-08 resume-paused-work — 9th no-op in a row; no build, no data touched
State identical to 12-07: adb empty, `device_ingest/` 827 files, no file under `device_ingest/` or `data/` newer than 12-01,
`phoneme_segment_edits.json` unchanged (07-10), all 3 repos clean and in sync at start (D `2c746db`, M `1e65392`, L `6d33c18`), no Java/Gradle
running. Re-read the 12-01..12-07 triage. Every open item is still waiting on one of these: the M phone test of `1e65392` (APK `FFTT04M/FFTT04M_20261007_021435.apk`),
Tier-B edits, a person at the GUI, or a user decision (capture-time gate go/no-go, train-negative redeploy, L icon colours, 14 WAVs, Coswara copy).
**Recommendation stands: pause this schedule** until the phone test happens or one of those decisions is given.

## 2026-12-09 resume-paused-work — 10th no-op in a row; no build, no data touched
State identical to 12-08: adb empty, `device_ingest/` 827 files, nothing under `device_ingest/` or `data/` newer than HANDOFF.md,
`phoneme_segment_edits.json` unchanged (07-10), all 3 repos clean and in sync at start (D `d7a5316`, M `1e65392`, L `6d33c18`), no Java/Gradle
running. Re-checked the 06-13 QUEUED list again: `.tar` dedup DONE 11-02, ALLDATA cancel DONE 10-29; auto image-gen and train-negative button
still await user re-confirmation. Every other open item still waits on the M phone test of `1e65392` (APK `FFTT04M/FFTT04M_20261007_021435.apk`),
Tier-B edits, a person at the GUI, or a user decision. **Recommendation stands: pause this schedule** until one of those happens.

## 2026-12-10 resume-paused-work — 11th no-op in a row; no build, no data touched
Same state as 12-09: adb empty, `device_ingest/` 827 files, `phoneme_segment_edits.json` unchanged (07-10), all 3 repos clean and in sync at
start (D `573ab18`, M `1e65392`, L `6d33c18`), no Java/Gradle running. Checked COUGH_ISOLATION's open boxes again: the `[ ]` Stage-B/raw-stream item
is the capture-time gate (user go/no-go after the phone test), and both `[~]` items are superseded or done (CoughVote; `pClipOOF` tooltip 11-24).
Nothing else is open. **Recommendation stands: pause this schedule** until the M phone test of `1e65392` (APK `FFTT04M/FFTT04M_20261007_021435.apk`)
happens or a user decision is given.

## 2026-12-11 resume-paused-work — blank `{}` settings-sidecar bug fixed in M + L (flagged 06-17, never fixed); rest still gated
Start state as 12-10: adb empty, `device_ingest/` 827 files, `phoneme_segment_edits.json` unchanged (07-10), all 3 repos clean and in sync
(D `79c9d6e`, M `1e65392`, L `6d33c18`), no Java/Gradle running. Broke the 11-run no-op streak by reading the TODO *prose* sections the
earlier runs skipped (they grepped only `[ ]` boxes): `SOUND_FRACTIONATION.md` §5 and `PHONEME_CODEBOOK.md` "UI (next build)".
- **Fixed:** `GalleryTransfer.writeMetaSidecar` and the public-storage migration wrote `{}` when a recording had no per-recording prefs
  (never opened, prefs wiped by a reinstall, or the clip belongs to the sibling app — M and L share `/sdcard/Documents/FFTT04M`).
  "Offer to desktop" refreshes every sidecar, so it also replaced a good surviving `<base>.json` with `{}` before the Viewer could restore
  from it. New `GalleryTransfer.hasMeta()`; both writers skip when there are no prefs. M `f10f344` (blue_sky), L `06395ec` (main), both pushed.
  M `assembleDebug` green (icon letter 'd', build 159), L `compileDebugKotlin` green. **Not device-tested.**
- New M APK `FFTT04M/FFTT04M_20261211_021210.apk` = M HEAD `f10f344` (CoughVote `1e65392` + this fix). Use it for the phone test instead of
  the 10-07 APK.
- Triaged, no change: §5 "per-file delete-as-acknowledged" — the offer/ack handshake exists (`UsbImporter` `fftt_usb_ack.json`), per-file
  incremental ack does not; it needs a phone to test, left. PHONEME_CODEBOOK UI (`decode_feedback.json` toggle) is already built in `RecordingsGrid`.
- **Remaining** (gated, unchanged): M phone test (now of `f10f344`); capture-time gate go/no-go; segedit retrain needs Tier-B edits;
  clip-gate tooltip GUI click; user decisions (linear device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap, L icon colours).

## 2026-12-12 resume-paused-work — no code change; two older flagged items triaged as already resolved
Start state: all 3 repos clean and in sync (D `b02cde9`, M `f10f344`, L `06395ec`), `adb devices` empty, no Java running.
Searched the .md files for prose flags ("known defect", "not fixed", "follow-up", "deferred"), not only `[ ]` boxes.
- `FFTT04M/HANDOFF.md` (and L) "KNOWN DEFECT: encodeFlac() writes invalid FLAC": **stale.** M `a31505e` made capture WAV-only;
  `encodeFlac` in M has no caller (dead code, left alone). The "FLAC preferred" comment above the save call is also stale.
- `*_decoded.json` glob hazard: the four files now in `data/codebooks/` (dbg, p3, harvest, ALLDATA) share **no clip ids**, so
  none overrides another in the grid today.
- **Remaining** (unchanged): M phone test (APK `FFTT04M/FFTT04M_20261211_021210.apk`); capture-time gate go/no-go; per-file USB
  delete-as-acknowledged (needs a phone); segedit retrain needs Tier-B edits; clip-gate tooltip GUI click; user decisions (linear
  device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap, L icon colours).

## 2026-12-13 resume-paused-work — no code change; one more old flagged item triaged as resolved
Start state: all 3 repos clean and in sync (D `20b1a30`, M `f10f344`, L `06395ec`), `adb devices` empty, no Java running, no emulator AVD configured.
- `FFTT04M/HANDOFF.md` "Wavelet ORD slider value clipped at the minimum" (06-05/06): **resolved in code.** `ViewUtils.updateValueBarLabel`
  (shared renderer, `1d65819`) clamps the value bar so it stays at least 46 dp × uiScale tall inside the slider. Checked by reading the code, not on a screen.
- **Remaining** (unchanged): M phone test (APK `FFTT04M/FFTT04M_20261211_021210.apk`); capture-time gate go/no-go; per-file USB
  delete-as-acknowledged (needs a phone); segedit retrain needs Tier-B edits; clip-gate tooltip GUI click; user decisions (linear
  device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap, L icon colours).

## 2026-12-14 resume-paused-work — nothing autonomously actionable; no build, no data touched
Start state: all 3 repos clean and in sync (D `77ce618`, M `f10f344`, L `06395ec`), `adb devices` empty, no Java running,
`device_ingest/` 827 files, `phoneme_segment_edits.json` unchanged (07-10). Re-ran the prose-flag search (not just `[ ]` boxes)
over the D and M design/handoff docs: no new open defect beyond those already listed.
- **Remaining** (unchanged): M phone test (APK `FFTT04M/FFTT04M_20261211_021210.apk`); capture-time gate go/no-go; per-file USB
  delete-as-acknowledged (needs a phone); segedit retrain needs Tier-B edits; clip-gate tooltip GUI click; user decisions (linear
  device head, the 14 WAVs, damaged Coswara copy, forest redeploy / M 0.65 stopgap, L icon colours).
- **Recommendation:** pause the schedule until the phone test happens or one of those decisions is given.

## 2026-12-15 resume-paused-work — nothing autonomously actionable; no build, no data touched
Start state: all 3 repos clean and in sync with origin (D `650db09`, M `f10f344`, L `06395ec`), no Java/Gradle running. Nothing to push.
Remaining items unchanged from 2026-12-14 (all device- or user-decision-gated). Recommendation stands: pause the schedule.

## 2026-12-16 resume-paused-work — nothing autonomously actionable; no build, no data touched
Start state: all 3 repos clean and in sync after fetch, `adb devices` empty, no Java running, `device_ingest/` 827 files,
`D:\AndroidProjects\data\codebooks\phoneme_segment_edits.json` unchanged (07-10), nothing newer than this file.
Remaining items unchanged from 2026-12-14 (all device- or user-decision-gated). Recommendation stands: pause the schedule.

## 2026-12-17 resume-paused-work — nothing autonomously actionable; no build, no data touched
Start state: all 3 repos clean and in sync with origin (D `272f665`, M `f10f344`, L `06395ec`), `adb devices` empty,
no Java/Gradle running, `phoneme_segment_edits.json` unchanged (07-10). Zero TODO/FIXME markers in any repo's Kotlin.
Remaining items unchanged from 2026-12-14 (all device- or user-decision-gated: M `1e65392`/`f10f344` phone test,
capture-time-gate go/no-go, raw-stream re-harvest, L icon colours, more Tier-B segment edits). Recommendation stands: pause the schedule.

## 2026-12-18 resume-paused-work — no code change; M unit tests run on the phone-test commit (28/28 pass)
Start state: all 3 repos clean and in sync after fetch (D `b7deec5`, M `f10f344`, L `06395ec`), `adb devices` empty, no Java running,
`device_ingest/` 827 files, `data/codebooks/phoneme_segment_edits.json` unchanged (07-10).
- Ran `gradlew :app:testDebugUnitTest` in M at `f10f344` (27 s): 28 tests, 0 failed, 0 skipped (26 cough tests + 2 template tests). They cover
  the detector, engine, phases, similarity and MFCC code only; **not** CoughVote/AutoReject or the 12-11 sidecar fix, which still need the phone.
  Side effect: M's local debug icon counter moved to build 160 ('e'); no new APK was made.
- The 09-30 "`*_decoded.json` glob, NOT fixed" note is not a live problem: only dbg/p3/harvest/ALLDATA remain there (no shared ids, 12-12).
- **Remaining** (unchanged, all need a phone or a user decision): see the 2026-12-14 list. Recommendation stands: pause the schedule.

## 2026-12-19 resume-paused-work — mobile CoughVote verified off-device (exact parity); no repo code changed
Start state: all 3 repos clean and in sync after fetch (D `9cdb7ed`, M `f10f344`, L `06395ec`).
- **A device was attached but is unusable for the phone test:** SM-T280 tablet `31000c9fbc058400`, Android 5.1.1 (API 22; M and L both need 23),
  running a PhoneBox desk panel, neither FFTT app installed, not in the known fleet. Only read-only queries were run; nothing installed.
- Compiled the unmodified M CoughVote sources on the desktop JVM with the bundled assets and scored all 1,354 labelled clips: both assets load,
  max difference from the desktop math 7e-7, 0 verdict flips at t=0.20. So the model load + fusion half of the phone test is covered.
- **Finding:** the 10-07 "DSP-only" trade-offs (also in the `AutoReject.kt` comment) are for a separately trained fuser that is not shipped.
  Real shipped DSP-only: 0.20 → 3.8 % coughs lost / 26 % rejected, 0.35 → 17.9 / 70.8 (documented 11.5 / 54.6). Fix options (user choice):
  correct the comment only, or ship the DSP-only fuser as a second asset. Detail + harness: `data/_vote_parity_20261219/`.
- **Remaining:** phone test, now only on-device HuBERT embeddings, AutoReject file moves, live capture, and the 12-11 sidecar fix
  (APK `FFTT04M/FFTT04M_20261211_021210.apk`); other items unchanged from the 2026-12-14 list.

## 2026-12-20 resume-paused-work — M reject-sensitivity dialog now shows the right numbers for phones without HuBERT
Start state: all 3 repos clean and in sync (D `a20a531`, M `f10f344`, L `06395ec`); only the unusable SM-T280 tablet attached (not touched).
- Closed the text half of the 12-19 finding, M `889dd6a` (blue_sky, pushed). The Gallery "Reject sensitivity" dialog quoted the with-HuBERT trade-offs
  on every phone. Without the HuBERT model it now quotes the shipped DSP-only ones (0.35 = ~18 % coughs lost, not ~10 %).
  `AutoReject.kt` / `CoughVote.kt` comments corrected too. Thresholds, default (0.20) and models unchanged.
- `assembleDebug` green (icon letter 'h', build 163), unit tests 28/28. The dialog has NOT been seen on a phone. The DSP-only numbers are in-sample.
- **Phone-test APK is now `FFTT04M/FFTT04M_20261220_021028.apk`** (replaces the 12-11 one).
- **Still a user choice:** whether to ship the separately trained DSP-only fuser as a second asset (documented 0.35 → 11.5 / 54.6).
- **Remaining:** phone test (on-device HuBERT embeddings, AutoReject file moves, live capture, 12-11 sidecar fix, this dialog); other items
  unchanged from the 2026-12-14 list, all needing a phone or a user decision.

## 2026-12-21 resume-paused-work — nothing autonomously actionable; no build, no data touched
Start state: all 3 repos clean and in sync after fetch (D `f93f515`, M `889dd6a`, L `06395ec`), no Java running, `device_ingest/` 827 files,
`phoneme_segment_edits.json` unchanged (07-10). Only the unusable SM-T280 tablet attached (one read-only model query).
- Re-ran the prose-flag search over the M/L/D docs: every hit is already triaged (12-05, 12-11 to 12-13) or listed below.
- Per-file USB delete-as-acknowledged is the only remaining pure-code item. Not built on purpose: it deletes recordings from the phone, so it needs a phone to test.
- **Remaining** (unchanged): phone test (APK `FFTT04M/FFTT04M_20261220_021028.apk`), then the user decisions in the 2026-12-14 and 2026-12-20 entries.
  Recommendation stands: pause the schedule.

## 2026-12-22 resume-paused-work — nothing autonomously actionable; no build, no data touched
Start state: all 3 repos clean and in sync after fetch (D `b19c965`, M `889dd6a`, L `06395ec`), no Java running, `device_ingest/` 827 files.
Only the unusable SM-T280 tablet attached. Re-ran the prose-flag search over the D/M/L docs, including the old M roadmap: no new open item.
- **Remaining** (unchanged): phone test (APK `FFTT04M/FFTT04M_20261220_021028.apk`), then the user decisions in the 2026-12-14 and 2026-12-20 entries.
  Recommendation stands: pause the schedule.

## 2026-12-24 resume-paused-work — nothing autonomously actionable; no build, no data touched
Start state: all 3 repos clean and in sync after fetch (D `6c39656`, M `889dd6a`, L `06395ec`), no stashes, no Java running,
`device_ingest/` 827 files (none new), `phoneme_segment_edits.json` unchanged (07-10). Only the unusable SM-T280 tablet attached.
Re-ran the checkbox and prose-flag search over the docs: every hit is already triaged or gated.
- Gotcha: don't `find` over the whole workspace root (over 2 min, never finished); check `data/`, `device_ingest/` and the repos separately.
- **Remaining** (unchanged): phone test (APK `FFTT04M/FFTT04M_20261220_021028.apk`), then the user decisions in the 2026-12-14 and 2026-12-20 entries.
  Recommendation stands: pause the schedule.

## 2026-12-25 resume-paused-work — M fix: Listen-screen captures were still writing machine labels as if the user typed them
Start state: all 3 repos clean and in sync (D `0884a86`, M `889dd6a`, L `06395ec`); only the unusable SM-T280 tablet attached (one read-only model query).
- **Bug (M `e96ada7`, blue_sky, pushed).** The 06-20 change to `.phon` decodes left one caller behind: `MainActivity.onAutoCough` (capture while the
  Listen screen is open) still wrote an "auto-match (top 3)" `.txt`. `AutoReject` treats any `.txt` as a user label, so the gallery sweep skipped those
  clips, and the text reached `manual_comments.json` (3 July clips after the June clean-up; the source of the label pollution found 10-05).
- **Fix:** the capture path writes no `.txt`; `AutoReject.hasUserComment` ignores a file only if every line is machine output (empty, unreadable or mixed files
  still protect the clip). 6 new unit tests, 34/34 pass, `assembleDebug` green (letter 'j', build 165; needed the `rm -rf app/build/kotlin` workaround).
  **NOT device-tested.** Phone-test APK is now `FFTT04M/FFTT04M_20261225_021143.apk`.
- **Behaviour change to expect:** a gallery sweep can now move old auto-match-only clips to `rejected/` (recoverable). `ClipMatcher` + the 2 MB
  `cough_ref.json` have no caller left; kept, removing them is a user choice. Clips captured on the Listen screen are still not auto-rejected at capture
  time (only by the sweep), unlike background captures; left alone.
- **M/D shared-DSP check** (comment-stripped diff of all 15 shared files): WholeClipFeatures, FFTUtils, CoughDsp, CoughForest and 7 others are identical. The only
  value difference is `ridgeHiHz`: M 1000, D 2000 (D `fd9a9c9`, 07-10). Harmless today: `cough_ref.json` predates it. **Don't re-export `cough_ref.json` from D
  for M without matching that value.**
- **Seen, not acted on:** M's bundled `codebook_hubert.json` is from 06-23 and D's live `p3_phonemes.json` from 09-29 (added breathing data, 24 vs 5 "C" units).
  Whether the newer one decodes the user's device clips better on the phone's settings is unmeasured; it can be measured on the desktop without a phone.
- **Remaining:** phone test (now also: capture on Listen, confirm no `.txt` appears, then run the sweep); the codebook comparison above; other items unchanged
  from the 2026-12-14 and 2026-12-20 lists.

## 2026-12-26 resume-paused-work — phone codebook (06-23) vs desktop codebook (09-29) measured; do not swap it in as is
Start state: all 3 repos clean and in sync (D `1172131`, M `e96ada7`, L `06395ec`); only the unusable SM-T280 tablet attached. No code, model or codebook changed.
- Closed the 12-25 open item. 1,164 of the 1,354 labelled device clips trained the 09-29 codebook, so its recipe was also rebuilt 3 times with recording days held out.
- **Clips recorded after 06-23** (fair to both): AUC June 0.820, Sept held-out 0.885; score>0 recall / FP 89.2 / 46.1 vs 83.0 / 18.1.
  Over all device clips they tie (0.867 vs 0.860); Coswara ties too (0.876 both).
- **But the AutoReject letter rule** (>= 80 % noise/voice windows) would lose more coughs: 3.1 → 7.6 % (non-coughs rejected 14.2 → 38.5 %).
  CoughVote already does most of that rejecting; the two rules combined were not measured.
- **User choice:** keep June (current), or ship Sept together with dropping/tightening the letter rule. A straight swap is not recommended.
- Gotcha: running `PhonemeCodebookCli` with plain java (so folds can run side by side) fell back to CPU; the words match CUDA 99.76 %, 0 verdict flips on 348 clips.
- Everything: `data/_codebook_compare_20261226/RESULTS.md`.
- **Remaining:** phone test (APK `FFTT04M/FFTT04M_20261225_021143.apk`); this codebook choice; other items unchanged from the 2026-12-14 and 2026-12-20 lists.

## 2026-12-27 resume-paused-work — AutoReject's letter rule measured together with CoughVote: it adds little and costs coughs
Start state: all 3 repos clean and in sync (D `970f1da`, M `e96ada7`, L `06395ec`); only the unusable SM-T280 tablet attached.
- `:desktop:deviceCoughGate` gained `-Dvote.oofcsv=<path>` (per-clip out-of-fold votes) and a sweep of the shipped fuser without HuBERT. Run with
  `vote.nosave`; `data/codebooks/*.json` md5-identical before and after. No M/L change, no jar built.
- **Coughs lost / non-coughs rejected at 0.20, all device clips:** vote alone 6.6 / 87.5; plus June letters (phone today) 8.4 / 88.5; plus Sept letters
  13.0 / 91.1. Day-resampled extra loss: June [0.0, 3.9] points, Sept [2.8, 9.9].
- **User choice (recommended):** apply the letter rule only when there is no HuBERT embedding. That also makes the Sept codebook safe to ship for display.
- **Small M text fix to bundle with it:** without the HuBERT model the presets lose 1.8 / 5.9 / 11.0 / 22.4 % of coughs out-of-fold, not the in-sample
  1.0 / 3.8 / 8.4 / 17.9 % quoted in the dialog and `AutoReject` comment.
- Everything: `data/_combined_reject_20261227/RESULTS.md`.
- **Remaining:** phone test (APK `FFTT04M/FFTT04M_20261225_021143.apk`); the choice above; other items unchanged from the 2026-12-14 and 2026-12-20 lists.

## 2026-12-28 resume-paused-work — M reject-sensitivity dialog now quotes out-of-fold losses for phones without the HuBERT model
Start state: all 3 repos clean and in sync (D `d142a1a`, M `e96ada7`, L `06395ec`); only the unusable SM-T280 tablet attached.
- Closed the "small M text fix" from 12-27: M `8f7c7b5` (blue_sky, pushed). DSP-only presets now read ~2/7, ~6/28, ~11/48, ~22/72 (% coughs lost /
  % non-coughs rejected) instead of the in-sample ~1/4, ~4/26, ~8/46, ~18/71. The `AutoReject` comment also says the figures are the vote alone,
  without the letter rule. Text only: no model, threshold or rejection behaviour changed. 34/34 unit tests, `assembleDebug` green (letter 'k', 166).
  Dialog not seen on a phone.
- **Remaining:** phone test (APK `FFTT04M/FFTT04M_20261228_020922.apk`); user choice on the letter rule / Sept codebook (12-27 entry); other items unchanged
  from the 2026-12-14 and 2026-12-20 lists. No other item is open without a phone or a user decision.

## 2026-12-29 resume-paused-work — M/L fix: a phone-to-phone transfer cut off mid-clip left a truncated recording that was never re-sent
Start state: all 3 repos clean and in sync (D `07bd46f`, M `8f7c7b5`, L `06395ec`); only the unusable SM-T280 tablet attached.
- Found by reading `GalleryTransfer.importBundle`: it wrote straight to the final file name, so after a drop the half `.wav` counted as "already present" on retry.
  A half-received `.txt` could also replace an existing label. Now written to `<name>.part`, renamed when complete (M `c8ebad8`, L `07ca175`, both pushed).
- Also: settings of clips that arrived before the drop are applied; entry names containing a path are ignored.
- 3 new unit tests (`GalleryTransferWriteTest`); M 37/37, L 5/5; both `assembleDebug` green (M letter 'l' 167, L 'O' 40). Not tested on a phone.
- **Not covered:** recordings already truncated by an earlier dropped transfer are not detected or repaired; delete them on the receiver and transfer again.
- **Remaining:** phone test (APK `FFTT04M/FFTT04M_20261229_021011.apk`; add: break a transfer half-way, retry, check the clip is complete); user choice on
  the letter rule / Sept codebook (12-27 entry); other items unchanged from the 2026-12-14 and 2026-12-20 lists.

## 2026-12-30 resume-paused-work — M/L fix: a partial USB transfer could delete recordings the desktop never received
Start state: all 3 repos clean and in sync (D `3deb57d`, M `c8ebad8`, L `07ca175`); only the unusable SM-T280 tablet attached.
- **USB delete (M `c32dcd6`, L `90722da`, both pushed).** The phone ignored the ack's `received_count`: with a delete armed, an ack for 90 of 100 clips deleted
  all 100. It can happen when the desktop pulls a different folder than the one offered (it takes the first with any `.wav`). Now anything short of the full
  offer deletes nothing and shows "Transfer incomplete". A half-pushed ack no longer reads as "all received"; a stale public ack is cleared before each offer.
- **Label loss (M `c32dcd6`).** `ClipBackfill`'s auto-match cleanup (runs once per install, so again after a reinstall) deleted any `.txt` starting with "auto-match",
  including a note typed below the dump (the comment dialog puts the cursor there). It now removes pure dumps only.
- Checked `data/manual_comments.json`: 3,262 of 4,693 entries hold a dump, none has a user note after it, so desktop `CoughTruth.userText` (reads only the text
  before a dump) loses nothing today. Notes the cleanup already deleted on a phone would not show there and can't be recovered.
- 4 new unit tests (`UsbAckTest`); M 41/41, L 9/9; both `assembleDebug` green (M letter 'm' 168, L 'P' 41). The dialogs were not run on a phone.
- **Seen, not changed:** `MixedClipBreaker.writeComponents` skips a component whose write fails, and the original is still archived to `rejected/` (recoverable).
- **Remaining:** phone test (APK `FFTT04M/FFTT04M_20261230_021137.apk`; add: USB offer, full and interrupted); user choice on the letter rule / Sept codebook
  (12-27 entry); per-file delete-as-acknowledged; other items unchanged from the 2026-12-14 and 2026-12-20 lists.

## 2026-12-31 resume-paused-work — M fix: splitting a mixed clip could lose a part or overwrite an earlier one
Start state: all 3 repos clean and in sync (D `da0071e`, M `c32dcd6`, L `90722da`); only the unusable SM-T280 tablet attached.
- Closed the 12-30 "seen, not changed" note (M `99050eb`, blue_sky, pushed). `MixedClipBreaker.writeComponents` skipped a part that failed to write and the original was still
  moved to `rejected/`. Now it is all or nothing: on a failure that attempt's parts are removed, the original stays, and the screen says so.
- Second problem, same function: restoring an original and splitting it again overwrote the earlier parts, including a label the user had corrected. Parts with
  identical audio are now reused with their label; different ones get the next free number (`_c2`, ...).
- 4 new unit tests (`MixedClipWriteTest`); M 45/45; `assembleDebug` green (letter 'n', 169). L has no mixed-clip splitter. Not run on a phone.
- **Remaining:** phone test (APK `FFTT04M/FFTT04M_20261231_021013.apk`; add: split one mixed clip, restore the original, split again); user choice on the letter rule / Sept codebook
  (12-27 entry); per-file delete-as-acknowledged; other items unchanged from the 2026-12-14 and 2026-12-20 lists.

## 2027-01-01 resume-paused-work — D fix: desktop label files could be wiped by a crash, and ingested labels overwritten
Start state: all 3 repos clean and in sync (D `cfb19d1`, M `99050eb`, L `90722da`); only the unusable SM-T280 tablet attached.
- **D `11415fa` (pushed), new `LabelStore.kt`**, used for `manual_comments.json`, `decode_feedback.json`, `decode_feedback_labels.json`, `phoneme_segment_edits.json`:
  - A crash mid-save left a cut file; it loaded as empty without a word and the next save overwrote all labels. Saves now replace the file atomically, and a damaged
    file is copied to `<name>.damaged-<time>` first. A file that can't be read or set aside refuses the change (message on stderr only, no dialog).
  - `Ingester` wrote `manual_comments.json` behind the grid's in-memory copy, so the next comment in the same session dropped the labels just ingested. It now goes through
    `ManualComments`, and every change is applied on top of the file as it is now (also covers `:desktop:ingestClips` run beside an open app). If the labels can't be saved, the retrain is skipped.
  - A running app therefore picks up outside changes to these 4 files at its next edit, not only at launch. Codebook / decode JSONs are unchanged (still read at launch).
- Checked: first desktop unit tests (`:desktop:test`, 6/6); copies of the 4 live files round-trip with equal content (4,693 comments). Live files md5-unchanged. All 827 `device_ingest/`
  clips still have a label, so no ingested label is missing today. Jar 'w' (386). Not clicked through in the GUI.
- **Remaining:** unchanged: phone test (APK `FFTT04M/FFTT04M_20261231_021013.apk`); user choice on the letter rule / Sept codebook (12-27 entry); per-file delete-as-acknowledged;
  other items from the 2026-12-14 and 2026-12-20 lists.

## 2027-01-02 resume-paused-work — M/L fix: a cough that could not be written was announced as saved; D fix: USB import could take the wrong folder
Start state: all 3 repos clean and in sync (D `7eb584f`, M `99050eb`, L `90722da`); only the unusable SM-T280 tablet attached. Nothing was paused; found by reading failure paths.
- **Capture (M `120945f`, L `1d2a5ff`, both pushed).** With full storage, background and Listen capture ignored the write error: a cut-off `.wav` could stay in the gallery and the alert and
  counter still said "saved". Now the partial file is removed, the alert says "Cough NOT saved", and the count covers real files only. A manual fragment that can't be saved stays frozen on screen.
- **USB import (D `a1eaa86`, pushed, jar 'y' 388).** The importer pulled the first folder holding any `.wav`, so an app without public-storage access had old public clips pulled instead of its offer, and L's
  private folder was never looked in. Now the newest offer wins and its folder is pulled first. With no readable offer ("pull anyway"), the ack used to carry the import folder's running total, which a
  waiting phone could read as "all received" and delete; now no ack is sent then.
- Tests: D 10/10 (4 new, `UsbImporterTest`), M 47/47 and L 11/11 (2 new each, `CoughWavTest`); `fatJar` and both `assembleDebug` green (M letter 'p' 171, L 'R' 43).
  Not run on a phone and the USB path not run against a device. No codebook or label file touched.
- Gotcha again: L failed with "Unresolved reference" to `ViewUtils.kt` functions; `rm -rf app/build/kotlin` (stale compiler cache) fixed it.
- **Remaining:** phone test (APK `FFTT04M/FFTT04M_20270102_021352.apk`; add: USB offer with and without "All files access"); user choice on the letter rule / Sept codebook (12-27 entry);
  per-file delete-as-acknowledged; other items unchanged from the 2026-12-14 and 2026-12-20 lists.
