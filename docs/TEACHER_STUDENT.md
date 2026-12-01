# NEW-F — Radar-as-teacher design (Wi-Fi-only student)

Status: distillation machinery implemented (`teacher_student.py`, tests pass);
training runs are bound to the Phase-10 protocol. No performance claims.

## Rationale (from Ph9 fusion study)

- Radar (rad_aux view) alone beat CSI on the fine task at 6 s (.450 vs .361),
  driven by **statics** (standing +.110 recall): distance/Doppler from radar
  disambiguates poses that CSI confuses. Gestures were CSI-driven
  (squatting −.379 when radar enters).
- The directive forbids increasing radar reliance. So radar may teach, never
  serve: at inference the student is Wi-Fi-only.

## Design

1. **Teacher**: current fused pipeline (shipped CSI + rad_aux features,
   logreg — deterministic, strongest fused model in Ph9). Computed ONCE per
   train fold; soft labels cached. The teacher is never retrained during
   student hyperparameter search.
2. **Student**: Wi-Fi-only trunk (NEW-D `SetMLP`/`LinkTransformer` on
   multi-link features; until Phase-10, single-link shipped features).
3. **Loss**: `alpha·CE(hard) + (1-alpha)·KL(student_T‖teacher_T)·T²`,
   T=4.0, alpha ∈ {0.5, 0.8} pre-registered (alpha=1.0 arm = hard-label-only
   control; this arm existing is what makes "distillation helped" testable).
4. **Leakage guards** (code-enforced):
   - `assert_student_features(names)` rejects any radar-derived column.
   - Teacher soft labels derive from train-fold fused features only; test
     folds never produce teacher outputs.
   - Student selection (seeds, alpha arm, early stop) uses grouped CV BA of
     the STUDENT only.
5. **What the teacher should teach** (pre-registered expectations, checked
   per class): statics recall (standing/sitting) transfers; gestures should
   be unaffected or the alpha=1 arm wins. If neither arm beats the hard-label
   control paired-by-seed, distillation is declared unhelpful for this task
   and dropped — a valid negative result.

## Four-node extension

With 12 links the student gets spatial diversity radar never had; the
expectation reverses (student should exceed the two-node teacher). The
teacher then anchors a *floor*: Phase-10 reporting includes student vs
teacher-vs-student paired deltas.
