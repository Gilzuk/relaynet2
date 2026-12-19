# Active Context (update this file first, every session)

**Overleaf sync keeps the mirror's own folders (2026-12-12):** `scripts/overleaf_sync.py` cleared the whole published tree before staging the thesis. A fresh clone adopts `relaynet2-thesis/main` and rebuilds on top of it, so `make overleaf-repo` would have deleted `seminar/`, `submission/` and `supplements/` (added in the mirror itself) in an ordinary fast-forward push. Now the folders in `PRESERVED` are carried over from the published head, the README sections that link to them are kept, and published commits touching only them or README.md are adopted by fast-forward instead of refused. `tests/test_overleaf_sync.py` (15 tests) covers it, including two mutation checks; the 21 existing Overleaf tests still pass. Docs: thesis/OVERLEAF_SYNC.md, CLAUDE.md. Fix branch `claude/overleaf-sync-keep-published`, PR into main at the author's request. No thesis source, PDF or experiment changed; nothing was published to the mirror.

**Methods/appendix wording revision (2026-10-17):** At the author's request, the main chapters now emphasize actual configurations, sample/epoch counts, optimization, checkpoint selection and evaluation. Run dates and detailed missing-RNG commentary were removed from the body; commit IDs, code paths, execution records and concise availability limits are in Appendices 9.2–9.3. Section 4.3.4 explicitly says reproduction steps are in Git. Table/figure environments, labels and scientific result data are unchanged. Reviewed source/PDF commit: 929d71bd1e14fcb1bf90013fd0aa393a7c22d77f. PDF SHA256 f55ac2e3553af73f53bd241959a14e7395a4c4c1e5bbddc4ff2ddc67a9a0660e; 119 numbered body / 135 physical pages (13 front, 3 back). PDF, preview, bundles and both README sources synchronized. Verifier 892/0; 24 focused tests pass, including two mutations checking the relocated runtimes. All 21 advisor-email quotes and new page references verified and pinned to this PDF; drafts remain unsent. Report docs/methods_provenance_revision_2026-10-17.md; evidence results/reproduction/validation/methods_provenance_20261017. New review branch docs/methods-provenance-appendix-20261017 is based on main 8734afb; merge and generated-mirror publication for this revision remain pending. No experiment or background task was started, stopped or rerun. Earlier status notes below retain their historical scope.

**Merge integration (2026-10-17):** The author authorized merging the reviewed PRs. PR #189 is merged at 2b817cde45e5fe09d4824b0c33826623a5f53394. PR #188 integrates that main without changing its reviewed PDF or experimental code/data; its unsent advisor drafts retain the immutable reviewed PDF link and verified quotations. Generated-mirror publication follows this integration and will be verified separately. The page-count interpretation remains an administrative qualification. No experiment was started, stopped or rerun; no email was sent. Earlier publication statuses below record their own snapshots.

**Earlier committee audit and email pointer (2026-10-17, pre-merge):** PR #189 is open at 908687650929a74a969f74fa679f67633b8c3793, based on main 5eb34ab. It fixes both README sources, BPSK bit-label disclosure and front-matter order; all six scientific feedback items remain addressed. PDF SHA256 4262e711607c6cdf1e0cd877754b7883ee3300305118ddb45e0c1aeea7c206c6, 120 body/136 physical pages; verifier892/0, 32 document regressions pass. The public faculty rule does not explicitly exclude front/back matter, so written confirmation of the local counting convention remains an administrative qualification. PR #188's unsent emails now pin this corrected PDF; all 21 quotes still match on unchanged body pages. Neither #188 nor #189 was merged; mirror main remains0278959 until source integration and regeneration. No experiment started/stopped, no advisor email sent. See docs/committee_submission_audit_2026-10-17.md in #189.


**Overleaf mirror synchronized (2026-10-17):** At the author's explicit request, relaynet2-thesis/main was advanced by guarded fast-forward from abf77f815abee45cc79853e1fc3839789d9f0172 to 0278959d9e981f0e0b8d8e7dcef0c8d3dab1c1a9, generated from merged relaynet2/main 5eb34ab3ed01bc9df17498358656965af2fa916b. All 52 remote files match the reviewed clean bundle, and the fetched thesis.pdf is byte-identical (SHA-256 9be23d2c30ad49d793ec5ab029c12d669d4f91a02164ab7f6fea70314406207c). Old mirror also matched its fe8198b bundle exactly; no independent edits were overwritten. 17 files changed. CLI push lacks credentials; connector published the verified tree under the author's GitHub identity Gilzuk. Sparse-checkout inheritance initially made the sync script report an incorrect no-op; regenerated with process-local core.sparseCheckout=false and core.sparseCheckoutCone=false and checked every file before publication. No script, thesis source or experiment was changed. Overleaf itself still needs GitHub Pull. PR #188 remains the open submission-document PR; its verification report records this publication. No email was sent.

**PDF-quoted advisor email (2026-10-17):** The author requested evidence quoted from the latest PDF. The short email now supports all six Khina responses with 21 direct excerpts and printed page/section references, including missed-target bounds, MLP-only matched scope, block normalization, causal context and the ten-pilot uncertainty. Every quotation matches the cited PDF text after line-wrap/hyphenation normalization; all Chapter 5 header pages in the cited range were checked. The quotation inventory records PDF and email SHA-256 values at thesis/submission/email_quote_evidence_2026-10-17.json. Current main/PDF remains 5eb34ab3ed01, SHA-256 9be23d2c30ad49d793ec5ab029c12d669d4f91a02164ab7f6fea70314406207c. Continue the existing open submission-document PR #188 on docs/final-submission-review-20261017; no merge requested in this follow-up. No model, result or manuscript/PDF bytes changed; no full tests/rebuild or experiment changes needed. The email remains unsent. This note supersedes earlier publication-next status in this file.

**Submission review and advisor drafts (2026-10-17):** PRs #185/#186/#187 are merged; current reviewed main is 5eb34ab3ed01bc9df17498358656965af2fa916b, tree-identical to the CI-passing #185 head 6cbd90d. No open PR remained at completion of that review. All six Khina requests pass the final targeted readiness check; current report: docs/submission_readiness_review_2026-10-17.md. Fresh verifier 892/0, assessment and provenance pass; PDF/preview/bundle PDFs match, 120 numbered / 136 physical pages, all Ch. 5 running headers checked, six relevant PDF pages visually reviewed. Unchanged-code evidence remains 386 tests passed, 3.10–3.12 CI passed, 48 checkpoints / 70 hashes audited. Updated both unsent advisor drafts with the immutable current PDF link, correct archive, integer-tie statistics, VAE inference, missing-state/coded-weight limits and full-plan execution limits. No full-budget job was started/stopped; no email sent. This new branch is submission-document-only; manuscript/results/model code remain unchanged. Author requested commit and final review; publication proceeds through a separate PR into main. Earlier in-progress/publication-next notes below are historical and superseded.

**Committee/README audit (2026-10-17):** Fresh review against source main 5eb34ab and generated mirror 0278959. All six round-2 scientific requests remain addressed within scope; additional fixes remove stale README 16-QAM floor/infinite-gain/equivalence claims and unmatched numeric summaries, correct the broken API example, and add actual environment/runner/seed/evidence limits to both README sources. Mirror README is changed through scripts/overleaf_project.py, not directly. Thesis §4.1.1 now distinguishes BPSK bit labels used by different drivers; acknowledgments precede abstract. Clean rebuilt PDF/preview/bundles: SHA256 4262e711607c6cdf1e0cd877754b7883ee3300305118ddb45e0c1aeea7c206c6, 120 numbered body / 136 physical pages; only PDF text pages 3/4/5/40 changed. Fresh verifier 892/0, evidence/model/provenance checks pass; 32 document/verifier regressions pass; corrected README example repeats exactly; 21 email quotes still match. No scientific data/model/runner/background state changed. Report docs/committee_submission_audit_2026-10-17.md, evidence results/reproduction/validation/committee_20261017. Formal qualification: public December 2025 faculty guidance says 120 pages including appendices but does not explicitly exclude front/back matter; local rules assume exclusion, and no written faculty clarification was found. Confirm the accepted count before unconditional submission clearance. Standalone license text is absent despite setup.py's MIT classifier. New fix branch audit/committee-readme-20261017 targets main; PR #188 remains the separate submission-draft PR. Neither merge nor generated-mirror publication is implied by local preparation. No email sent.


**Full runner review (2026-10-17):** PR #185's stale-output false match, ignored verifier failure, archive-driven dependency cycle, rare-event replicate command, shared-file evidence loss and missing RNG bootstrap are fixed. The 73-entry plan separates 3 archive references and 2 archive analyses from 68 producers. Default Python/NumPy/Torch seed 42, deterministic Torch, local seed preservation, per-step snapshots, checkpoint retention and failure blocking are documented. 19 runner regression tests pass; full suite 386 passed (one existing warning), numerical verifier 892/0, retained-model and archived-assessment checks pass. PR #186 merged at 200fdaeb7f614743510ea100ec3f706169f0e50a after Python 3.10–3.12 CI passed; its current thesis/PDF are included here. No full-budget experiments launched or stopped. Frozen-source integration at fef5916ad7c7049fe5814a9a825ef69de38d5dd3 regenerated ISI penalties from archived BER inputs: BYTE_MATCH, verifier passed, worktree removed. Evidence and source/input hashes are under results/reproduce_all/20261017-final-review-isi; test/audit logs under results/reproduction/validation/full_runner_20261017. Full-plan execution remains unperformed; missing historical states remain disclosed. Final evidence-only publication and CI are next. Details: docs/full_runner_review_2026-10-17.md.


**VAE review completion (2026-10-17):** PR #187 merged at 97ee4c72f7c09154efaeffa1ea38def073565927. Reviewed PR #186 against that main: Torch infer and NumPy _infer decode the latent mean; sampling is confined to training. Ch. 2 now agrees with §4.3.3 and limits its historical equality/paradigm claims to measured evidence, without implying equivalence or a causal generative-bias effect. Merged current main into the existing PR branch, preserving its history, all evidence and the statistical corrections. Rebuilt PDF/preview/bundles: 120 numbered / 136 total pages; VAE page inspected; verifier 892/0, no critical LaTeX warnings. No experiment or raw result changed. Report: docs/vae_inference_review_2026-10-17.md. PR #185 runner review is in progress; original runner falsely accepts untouched outputs and ignores verifier failure, and its plan cycles against the new registry.

**PR #184 merged; post-merge audit (2026-10-17):** Author requested merge and another audit. PR #184 merged at a714061cbc6abd111beba037a4a955cfeac27b2e with reviewed tree unchanged. New audit/postmerge-184-20261017 branch fixes a real signed-rank tie defect: use integer error-count differences (10,000 canonical / 100,000 coded bits), requiring and validating denominators. Historical 3K Transformer/DF at 20 dB changes p 0.05078125 -> 0.04296875; additional native S6/DF at 16 dB changes 0.03515625 -> 0.0546875. Exactly two significance classifications change; no learned canonical DF advantage, coded DF lead and raw BER data unchanged. Corrected analysis code/derived results pinned at 80b4545adcc66e4be1f435364f7ec927e87f6414; thesis archive now points there. Active 16-QAM scope prose now includes the equal-throughput control as well as adaptation. All 418 ten-pair results agree with independent sign enumeration; full suite 366 passed plus the later exhaustive test (final focused file 4 passed), numerical verifier 892/0, assessment and provenance pass. Merged-snapshot model audit passes all 48 checkpoints / 70 output hashes. PDF remains 120 numbered / 136 total; revised pages inspected and preview/bundles synchronized. Report: docs/postmerge_184_audit_2026-10-17.md. Publish the follow-up branch as a separate PR, not to the merged reproduction branch. No full-budget experiments launched/cancelled/modified, no advisor email, no exact historical reproduction or equivalence claim. Prior draft/unmerged status entries below are historical.

**Final skeptical/model/reproduction audit (2026-10-17):** The author approved commit, requested final audits, then explicitly added unsupported statements and missing researcher reproduction details. Audited base d29f8ee96664e5df8baa21a7e02e2a91ca9c665d. Corrected early normalization/CSI statements, initialization exceptions, I/Q input order, coded training recipe, nominal-budget/cGAN/decoder-causation/finite-grid claims and reproduction instructions. New scripts/audit_round2_models.py strictly loads all 48 retained checkpoints and verifies 70 inventoried output hashes; S6 nominal counts include unused C projections (2,080 native / 198 3K parameters). Newly explicit gap: the hosted coded job retained trial JSON but no trained classifier weights. Historical canonical RNG/weights/versions remain unavailable. No historical data or figure inputs changed, and no training was launched/cancelled. Researcher guide: docs/round2_reproduction_protocol.md; final findings/acceptance matrix: docs/final_skeptical_model_triage_2026-10-17.md. Assessment/model checks pass, numerical verifier 892/0, focused tests 64 passed (80.23s), PDF 120 numbered/136 total; revised pages inspected, no critical LaTeX warnings, preview/bundles synchronized. Commit/push to existing draft PR #184 is authorized; use [skip ci] to avoid duplicate full-budget jobs. This is technical closure within disclosed scope, not exact reproduction of every learned result, advisor approval, a merge, or email delivery. Do not infer that different seeds caused all discrepancies.


**Author-directed interpretation update (2026-10-17):** Treat the October runs as additional training replications and seed-sensitivity evidence. Numerical variation alone does not invalidate original measurements. Section 7.1.4, advisor drafts and reports now say so; all historical tables, plots, archived statuses and prior assessment values are preserved. Canonical bootstrap 20261017 supplies new realizations with unknown historical Torch states; sequence repeats IDs 0/1/2, and coded initialization stays 0. Do not label repeated IDs as independent new seeds or claim all differences are caused by changed initial seeds. The assessment adds seed_design metadata and validates complete sequence seed groups. No new training is launched. PDF remains 120 numbered / 136 total pages; numerical verifier 892/0; all 64 focused tests passed. Existing PR #184 remains draft for author review; this wording update is authorized for publication under the session's standing push instruction. No merge or advisor email requested in this turn.


**Completed rerun review (2026-10-17; supersedes live-status notes below):** All four hosted workers in run 39024026594 completed at frozen source c0394f0, exit 0, scientific status RETRAINING_DIFFERENCE_REQUIRES_REVIEW. Classical arrays match exactly. Archive job succeeded; commit dc7c02c00cbebdfb566362a810ab4b45cb6abbe0 contains every job (index missing_jobs=[]). No experiment was stopped or restarted. Section 7.1.4 now reports the new VAE gap, sequence penalty/spread changes, fresh canonical/coded paired tests and seed-42 control limits; historical tables and plots are unchanged. New scripts/assess_round2_reruns.py checks hashes and produces results/round2_rerun_assessment.json. Verification: 892 values / 0 inconsistencies, 64 focused tests passed; rebuilt PDF 120 numbered / 136 total pages, bundles and preview synchronized, revised pages visually inspected. Existing font-feature/duplicate table-anchor warnings remain, but no undefined refs/citations, missing characters or overfull boxes. Advisor drafts updated and unsent. Publish to existing draft PR #184 with [skip ci] to prevent duplicate experiments; do not claim a new CI pass or merge while discrepancies remain unresolved. Details: docs/round2_rerun_manuscript_update_2026-10-17.md.


_Last updated: 2026-10-17_

### Current state: merged thesis and separate reproduction branch

**Recovery update:** local run20261017-round2-v2 lost its managed session87408 after last heartbeat09:07:25 UTC. Marked INTERRUPTED_SESSION_LOST; no longer running. Recovered16 completed seeds/checkpoints and preserved last-live records. Four completed checks MATCH; 53 changed learned BER cells, classical baselines exact in both reached channels. Full BPSK architecture ordering unchanged; Transformer best3.723647162 vs published3.519872627 dB. Historical cause unresolved; original-driver MLP control rules out logging/checkpoint instrumentation for that control. New Round-2 reproduction Actions workflow runs four unfinished full-budget experiments independently, retains failed-job artifacts and commits evidence to this branch. No scientific driver/budget changes, no main merge. Inspect latest workflow and results/reproduction/gha-*-index.json for actual current status. Never treat an old RUNNING status or PID as a liveness guarantee. Email drafted but not sent; GitHub publication is not advisor receipt. Older setup/live notes below are historical.

**RNG audit update (2026-10-17):** historical canonical seed 42 controls training data, not Torch initialization/shuffling. Four full-budget native MLP controls at b4059e6 are archived under results/reproduction/20261017-rng-seed42: legacy repeats differ in 102/110 trial BERs; explicit Python/NumPy/Torch 42 plus deterministic algorithms match initial/final weights and all 110 BERs exactly on this host. Seeded vs published maximum mean-BER difference 0.00150 remains unresolved. Future suite runs declare all seed policies, require deterministic Torch algorithms and save global RNG states; preserve original study-local seeds. Ten focused tests pass, 47 evidence hashes verified. Hosted run 39024026594 stays at frozen c0394f0; no active jobs changed/restarted. Canonical_native completed 10:49:37 UTC with worker exit 0 and RETRAINING_DIFFERENCE_REQUIRES_REVIEW (635 fields, classical controls exact); artifact 12099095123 verified. Sequence/coded still running at the check; automated archival pending. PR #184 remains draft. New commit uses [skip ci] to avoid launching duplicate full-budget jobs during the active run; no CI pass is claimed for that commit. See docs/rng_reproducibility_audit_2026-10-17.md.

PR #183 merged at 42e3e386e0b6d1c137a84cf609b51e9581e7e69a after CI success. Published via GitHub connector because CLI push lacked credentials; remote tree matches the verified local tree. Archive 218a1c550cb8b917a95d9545c5211e109985bf38. Thesis 120 countable/136 total pages, verifier873/0, pre-Torch tests348 passed/4 skipped. The user authorized publication and then a separate reproduction branch, background execution, evidence/reference links and discrepancy reporting.

New branch experiments/round2-reproduction-20261017 is based on merged main. Runner and worker scripts, comparison tests and docs/round2_reproduction.md are prepared. Eight jobs cover corrected analysis, canonical AF/DF, factorization, Table6.7, matched coded and fresh native/3K canonical training. Canonical learned historical weights/RNG are missing; new seeded training is explicitly protocol replication. CPU Torch2.8.0 installed in /workspace/scratch/781ec23bff5d/repro-venv. Next: publish/freeze runner and launch20261017-round2 in the background, inspect/save initial evidence and report differences. No experiments claimed completed yet.

User also requested a concise resubmission email while preparation continues. Draft thesis/submission/email_to_khina_round2_resubmission_2026-10-17.md is prepared and shown in chat, not sent; the reproduction task continues without waiting for the advisor. Earlier approval notes below are historical.

### Local follow-up (2026-10-17): confirmation required before push

The author subsequently requested “Fix”. Both abstracts now specify real-tap factorization and hard/soft MLP scope; the Hebrew 1.23-times ratio, i.i.d. wording and QPSK BCJR endpoint were corrected and visually checked. Both abstracts fit one page. Final author reading is distinct from technical completion; no author sign-off or push permission is inferred.

The author explicitly said **do not push without confirmation**. Local branch
`fix/khina-round2-codex-review` is based on the reread PR #183 head `e58e94d`.
The previous draft against `af6e939` is safely stashed; do not reapply it wholesale,
because the latest PR already fixes its normalization, checkpoint, ranking and
scope findings. The follow-up preserves those commits and addresses the remaining
archive claim, formal notation, short diagnostics, and censored-spread interpretation.
Five diagnostic tables and three unweighted figures move to Appendix 9.7. Figure 9.4 is redrawn
from stored curves with three lower-bound markers; no experiment was rerun.
The existing snapshot e58e94d9d6136963ef56a9b3586f5b437d8075fd now identifies the
experimental code and data; the release tag is optional and must not be claimed to exist.
Verification: 873 cells / 0 inconsistencies; provenance clean; 347 tests passed,
4 skipped without optional PyTorch/Mamba-2; 119 countable pages / 135 PDF pages,
clean PDF build. The final examiner-style pass resolves both remaining presentation
choices: factorized counts lead Figure 6.7, and matched table columns come first.
Causality, loss-correlation, regeneration and budget statements are also qualified.
See docs/final_submission_review_2026-10-17.md. The unverified
five-of-nine caption is resolved by removing the unsupported count. Nothing pushed.

### Latest (2026-10-17): Khina's second round addressed (branch fix/khina-round2)

Dr. Khina sent six remaining points. All are addressed on `fix/khina-round2` (PR into main, not merged; wait for the
author's approval). Commits: 02459a0 (code and data: `ber_metrics.penalty_common`, `penalty_common_targets.py`,
`canonical_run_provenance.py`, tests, REGISTRY rows), 5d19033 (thesis + PDF), then docs.

- Canonical runs: Table 5.2 = `--exp 7.10 --retrain --skip-relays cgan` from b4059e6 (data 69a470c, 2,892 s);
  Table 5.3 = `--exp 7.8` from 4cf9753 (data d27fcf7, 746.6 s). New Table 4.2 (`tbl:canonical-runs`) lists each relay's
  training as executed. Unseeded init/batch order/VAE noise and unsaved weights are stated; the March checkpoints in
  `trained_weights_layernorm` are stale NumPy weights, not the canonical ones.
- Penalty rule: the reference fixes the target set; a missed target is a lower bound (snr_max - snr_ref), marked >=.
  All changed numbers are in thesis/CHANGELOG.md [Khina round 2] and the reply.
- Hebrew abstract: complexity/coded sentence re-drafted; NOT approved yet (thesis/HEBREW_ABSTRACT_SYNC.md).
- After merge (with approval): optionally create release tag `thesis-2026-10` and republish
  the mirror with `scripts/overleaf_sync.py --repo` under the author's identity.
- Verifier 873 cells / 0, 351 tests, provenance audit clean, 120 countable pages (136 PDF pages).
- Khina-checklist pass done (docs/khina_checklist_review_2026-10-17.md): use its K1-K9 classes as the checklist for any
  future change. Lessons: apply the thesis's declared paired test before writing 'no difference'; one reference curve per
  table row; matched/factorized results first; search for every statement of a claim when fixing one. Open judgement
  items: Fig. 6.7(a) plots joint counts; matched columns sit last in Tables 5.10/5.12/5.13; Table 9.5 'five of nine' was resolved in the local follow-up above.
- Implementation facts confirmed 2026-10-17 (external review): canonical learned relays (and both Hybrid branches)
  normalize each real axis to unit power and recombine without renormalizing (complex power 2; AF/DF power 1); Hop 2
  scales noise to measured power (relaynet/channels/fading.py). Sequence wrappers keep weights when loss < best - 1e-5,
  patience=0. The tag thesis-2026-10 does not exist; the manuscript instead cites the existing immutable snapshot.
- The Hebrew reminder email about the 17 Oct deadline exists only in chat; the author said not to commit it.
- Author's rule (2026-10-17): script names must be references, not embedded in the text. The thesis cites code as [C1]..[C40]
  via `\coderef{key}` (macros `\codeentry`/`\coderef` in thesis/main.tex); keys are defined in the ledger rows of
  appendices.tex (tbl:ledger). New experiments: add a ledger row and cite it; never write a .py/.json name in prose.
  The same applies to reply emails (refer to the ledger entry).

### Latest (2026-10-14): reply to Khina made concise

At the author's request the reply was cut from 3,041 to 1,431 words, keeping every fix and its
location. Test statistics appear in one sentence only (the blind-regime p-values). The verifier and
test-suite counts, intervals and trial counts were dropped. A before/now table after the opening
summarizes each Khina comment (1–9, presentation) and each red-team finding (R1–R11, by topic, no
test statistics). Branch docs/khina-email-concise (PR #182).

### Latest (2026-10-14): reply to Khina extended with the changes since #175

`thesis/submission/reply_to_khina_2026-10.md` (still unsent) gains a section "Further changes beyond
your comments" covering the #175 and #178 changes that fall under none of his nine comments: the
ten-pilot lead (not resolved), the blind lead (0–12 dB only), the 58–82× timing, then H5/H2 wording,
the training-distribution and one-machine disclosures, Table 6.6/6.7, and smaller corrections. The
opening paragraph points to it. Branch docs/khina-email-since-175.

### Latest (2026-10-14, final): #178 merged (fe8198b); mirror abf77f8

The author: "Approve and confirm dr khina fixes were not overridden".
- **Khina check before merging.** Every sentence #178 removed or rewrote was traced with `git log -S`;
  only two came from the Khina round (52e1126, comment 3, Sec. 7.1.1 AF paragraph). The page-budget
  rewrite had attached "about 0.02 at 4–8 dB" to the fixed-gain margin (actually 0.024–0.035); fixed
  so it is the variable-gain margin again, with "still outside the MLP's 95% interval" restored and
  "worse than either conventional AF" (true for both). Two September caveats trimmed for pages were
  restored (Sec. 7.6 "in the evaluated settings… depending on the target"; Table 8.1 H5 "a
  substantial lead at QPSK" and the scope). A phrase check of all nine Khina comments plus the
  presentation notes and abstracts found nothing lost. Interval claims re-derived: fixed-gain margin
  0.00344 vs MLP ±0.00296 (outside), VAE 0.00248 vs ±0.00303 (inside).
- 120 countable pages, verifier 732/0, provenance clean, 347 tests; CI green on 3.10/3.11/3.12.
- **Merged** as fe8198b; **mirror** republished as abf77f8 ("Thesis at fe8198b (clean)", author
  identity via env vars; repo user.name unchanged).
- **Hebrew margin sentence (0.003–0.007) approved by the author on 2026-10-14** ("Approve Hebrew").


### 2026-10-14: red-team fixes on fix/red-team-findings, #178 (#177 closed as superseded)

The author asked: "Merge 176, delete merged branches, apply red team findings in new PR".
- **#176 merged** (225d70e).
- **Branch deletion skipped** at the author's direction ("Skip deletion"), after the session proxy
  refused `git push origin --delete` (HTTP 403). The merged remote branches stay.
- **Red-team fixes (all but R9)** on `fix/red-team-findings` (branched from 225d70e; #177 merged into
  it, so the PR supersedes #177, which should be closed). Outcome table in the report.
  - R1: blind lead "resolved 0–12 dB (Wilcoxon p ≤ 0.003), not 14–20 dB (p ≥ 0.40; 19/50 draws at
    20 dB)"; corrected intervals (MLP ±0.0046 hierarchical, CMA ±0.0140, DD-MLSE ±0.0361 at 8 dB);
    Table 6.1 layer 4 now quotes 8 dB (0.0955 vs 0.1182).
  - R2: H1 margin 0.003–0.007 by gain rule in both abstracts, Ch. 5, 7.1.1, finding 1, Table 8.1.
    **The approved Hebrew abstract's number changed; the author must re-read it.**
  - R7: `e6_complexity_ported.py` panel (b) uses the Table 5.11 protocol (single-threaded, warm-up,
    median of 7); data committed; `scripts/plot_e6_timing.py` draws Fig. 6.7(b); 58–82× (was an
    unsourced 30–90×; multithreaded without warm-up gave 4–16×).
  - R3, R4, R5, R6, R8 (1.4–2.3 dB), R10, R11 applied. R9 not applied (Globecom 2026 not yet held).
  - Verifier 732/0 (new `prose:timing-mmse-median`; E6blind, af-conventional, layers extended);
    provenance clean; 347 tests; 136 PDF pages, **120 countable**, 0 overfull boxes. Page budget held
    by tightening wording in Ch. 5, 7, 8 (no content removed beyond restatements).
- Merged as fe8198b after approval; mirror abf77f8 (see above).


### Latest (2026-10-13, red team): adversarial review of main 4bac934, report only

The author asked for a red-team review before approving. Report: `docs/red_team_review_2026-10-13.md`,
on branch docs/red-team-review. No thesis change.

**High findings (they change a stated result):**
- **R1, blind regime.** e6_blind_ported.py's intervals pool triplicated classical draws (√3 too
  narrow) and treat the MLP non-hierarchically. `e6_blind_intervals.py` reran the protocol (means
  reproduce exactly). The MLP's lead over CMA is resolved at 0–12 dB, but not at 14–20 dB: p 0.40–0.84,
  and at 20 dB CMA is better on 31 of 50 draws. Table 6.1, Sec. 6.4 and Ch. 8 finding 8 cite 20 dB.
- **R2, H1 margin.** "0.007" is against the variable-gain AF. The fixed-gain AF stored in the same JSON
  is stronger at 0 dB (0.3384), which gives a margin of 0.0034.

**Medium findings:**
- R3: the matched coded comparison is information-asymmetric (|h1| goes to block DF only).
- R4: canonical relays are trained off the deployment distribution.
- R5: H5 is framed against strawman baselines.
- R6: Table 9.6's spreads need the cross-machine caveat.
- R7: Fig. 6.7(b) has no data and no generator.

**Low findings:** R8–R11. Seven attacks were cleared.

**Resolved 2026-10-14:** the author asked for all fixes in a new PR (see above).

### Latest (2026-10-13, final): #175 merged (4bac934); mirror a401ee4

The author approved "Merge and republish", and GitHub CI was green on 3.10, 3.11 and 3.12. #175 was
merged as 4bac934 (merge commit).

**Mirror.** `scripts/overleaf_sync.py --repo` was run with GIT_AUTHOR/COMMITTER set to Gil Zukerman.
The repo's user.name was left unchanged. Gilzuk/relaynet2-thesis main is now a401ee4, "Thesis at
4bac934 (clean)". It contains the October date, the H2 wording and the Sec. 6.4.2 rerun text.

**Checks re-run on main:**
- 136 PDF pages, 120 countable (last appendix folio 120);
- verifier 708/0;
- provenance clean;
- 347 tests.

**Branches.** fix/committee-audit-findings and exp/mamba-full-window-readout are fully merged and can
be deleted.

**Remaining author items (HANDOVER "Next"):**
- send the Khina reply (drafted, not sent);
- pull the mirror into Overleaf;
- the f174a3b mirror-identity rewrite (needs the author's OK).

### Earlier (2026-10-13, last): author decisions applied to #175

The author ruled on the three reads with "Hebrew ok, H2 explicit, October 2026":
- **Hebrew abstract:** approved, no text change. `thesis/HEBREW_ABSTRACT_SYNC.md` now says so.
- **H2 verdict in Table 8.1:** now "\textbf{Supported as matching}: DF matches or beats all AI methods at
  ≥ 6 dB with 0 parameters; none is detectably better".
- **Title pages:** all four (`main.tex` lines 330, 364, 462, 491) read October 2026 / אוקטובר 2026.

Rebuild: 136 PDF pages, 120 countable; 0 errors and 0 overfull boxes. HANDOVER's "Next" items 0, 1 and
4, the audit report and the changelog are updated. The merge of #175 still waits for the author's
explicit approval; after it, republish the mirror.

### Earlier (2026-10-13, later): Mamba rerun folded into #175

The author chose "Fold into #175" and "Footnote it". exp/mamba-full-window-readout was merged into
fix/committee-audit-findings (9f1415f).

**Sec. 6.4.2 edits:**
- Table 6.7: the Mamba-2 QPSK cell has a dagger. The caption explains it: the initialization misses
  1e-3 by 20 dB, and the other two seeds give +5.83 and +6.80. The caption's "Mamba spread the most"
  claim is replaced by "spreads did not reproduce in a rerun".
- The margin sentence adds "(3.14 dB at QPSK without the marked initialization)".
- The "reproducibility inverts" paragraph is replaced by the rerun result: ten of twelve best values
  within 0.25 dB, but not the spreads; bit-exact on one machine, but the Transformer seed moved by
  0.89 dB across machines; only the MLP was identical.
- The limitation paragraph adds one sentence: both look-ahead readouts made Mamba worse.

**Checks and companions:**
- New verifier check `prose:seq-rerun` (19 cells, MIN_CELLS 19). It was negative-tested: altered
  numbers are flagged. The verifier is at 708 cells, 0 inconsistencies.
- The provenance labels now name the Sec. 6.4.2 statements, and table_provenance.md is regenerated.
- Build: 136 PDF pages, 120 countable; 0 errors and 0 overfull boxes. The preview and both zips are
  rebuilt.
- Companions updated: rerun summary (0.22/0.88 corrected to 0.21/0.89), audit Outcome A2 row, reply
  (708 cells, Mamba bullet), REPRODUCE (rerun commands and the caveat that seeded training is exact
  only on one machine), thesis/CHANGELOG, HANDOVER (MR row).

**Still the author's:**
- the Hebrew abstract drafts;
- the H2 verdict wording;
- the title-page date ("September 2026", main.tex lines 330, 364, 462, 491);
- approval of #175, then the mirror republish.

### Earlier (2026-10-13): Mamba look-ahead rerun (audit A2), branch exp/mamba-full-window-readout

The author chose "rerun, show results first": no thesis text changes until they decide. Summary
and decisions: `docs/mamba_lookahead_rerun_2026-10-13.md`.

- **Code.** Both Mamba relays take `readout=` ("center" default and bit-identical to before; "last";
  "bidirectional", odd windows only). The parameter count is unchanged (3,027 / 3,004).
- **Runs.** Five experiments are registered in `provenance_audit.py`, all labelled not in the thesis:
  - `seq_models_on_memory_readout.py`, `_bidirectional.py`, `_rerun_controls.py` (MLP and Transformer
    in the same run);
  - `_repeat.py` and `_repeat_probe.py` (determinism).
- **Look-ahead result.** Look-ahead does not help Mamba. The "last" readout fails to train (BER about
  0.1 at 20 dB). The bidirectional readout is worse than the centre readout at every target on every
  channel. The MLP still leads everywhere.
- **Reproducibility result.** The published ISI spreads do not reproduce. Seeded training is bit-exact
  on one machine but not across machines with the same software:
  - Mamba-S6 seed 1 gave +4.32 on the earlier machine and +4.10 on the current one;
  - the Transformer seed 2 at QPSK gave +4.25 and +5.13;
  - the MLP was identical on both.
- **New finding.** The published Table 6.7 cell Mamba-2 at QPSK, +4.69 (2.12), has as its best seed
  one that never reaches 1e-3 (BER 1.8e-3 at 20 dB). Its penalty is scored over fewer targets. The
  cell feeds the "2.11 dB" margin and the "Mamba-2 by 2.12 dB" spread claim in Sec. 6.4.2.
- **Correction.** The first chat reading said the bidirectional readout "helps at QPSK". That is the
  same artefact, and it is corrected in the summary.
- **Waiting on the author.** Integrate or not; footnote or definition change for the Mamba-2 cell;
  fold into #175 or a follow-up. #175 is still unmerged and awaiting approval.

### Latest (2026-10-13, audit fixes): every committee-audit finding fixed; awaiting approval

The author asked "Can you fix thesis? Does it contradict previous changes?". Branch
fix/committee-audit-findings (off main, with the audit commit cherry-picked, so it supersedes
the report-only #174) applies all findings; the report's new "Outcome" section lists each.
Key facts established while fixing:
- Table 6.6's learned-relay column is the best-of-three-seeds penalty of the best size-sweep
  configuration (window 7; 433/433/289 parameters) from mlp_min_size_all_channels.json; the
  verifier now recomputes it (_best_sweep_penalty).
- H5's nonlinear-bias channel had been run (S3 of e6_sim_ported.py) but never reported; Sec. 6.2
  now reports 8 dB AF 0.0820 / DF 0.0377 / MLP 0.00108 (prose:nlbias). H5 itself kept.
- The 20 dB FER figures 20.23%/10.58% in Sec. 5.5 were in no committed file (initial import);
  replaced with coded_reliable_regime.json's 19.98%/10.64% (prose:coded-fer).
- Pilot sweep: 10-pilot Viterbi 0.0545 +/- 0.0108 contains the MLP's 0.0486; abstracts now say
  "not resolved at ten, leads at five" (prose:E6partial checks the interval).
- Mamba-S6/Mamba-2: causal scan + centre readout = zero look-ahead (energy shares 42.5%/34%
  checked as prose:mamba-lookahead); no rerun.
Contradictions with earlier changes: A4 reverses 7e3f933 (which had relabelled the init "LeCun,
not Xavier"; the code is Xavier); B5 adjusts 9dde972's H2 title scope (kept "no dominance").
Build: 136 PDF / 120 countable pages (limit 120), 0 errors/overfull, BibTeX 0 warnings (52
entries; LeCun no longer cited); verifier 689/0; 347 tests; provenance clean. Page budget was
met by tightening the new wording and pointing Ch. 8's closing list of untested items to Sec.
7.4. Reply (comments 1-3, opening counts), README, REPRODUCE, mirror template, Hebrew note and
e6 results README updated. Do not merge until the author approves; then republish the mirror.

### Latest (2026-10-13, committee audit): #173 merged; audit report only

The author approved and #173 merged (main 82875bc); mirror republished at 748962e = main
82875bc (author Gil Zukerman, thesis.pdf byte-identical); #171/#172 closed. The author then
asked for a last committee-level audit "marking every potential inconsistency with the subject
matter". Report: `docs/committee_audit_2026-10-13.md` (docs PR off main; nothing in the thesis
changed). Seven substantive findings, all checked against code or committed data:
A1 both abstracts say the MLP "leads at ten" pilots, but panel (a) gives Viterbi-est
0.0545 +/- 0.0108 vs MLP 0.0486 +/- 0.0017 (overlap) and panel (b) finds no difference at 10
pilots per block; A2 Mamba-S6 (causal loop) and Mamba-2 (tril SSD kernel) are read at the
window centre, so they never see the 5 future samples -- 42.5% of x[n]'s energy on the
[1,0.7,0.5] ISI channel -- confounding their Table 6.7 rows (the Transformer has no mask);
A3 Sec. 7.1.3 still says training uses the Rayleigh distribution; A4 Sec. 4.3.3 says He/LeCun
"not Xavier", but every PyTorch relay uses xavier_uniform_/xavier_normal_ (VAE: torch default);
A5 the Mamba blocks have no Conv1D or gate branch (S6 input is the channel mean; its C is
overwritten), and Mamba-2's gate is sigmoid; A6 Table 6.6's "Learned relay" column (+1.67,
+3.03, -2.26) is in no committed file and the verifier skips it, and +3.03 is worse than
Table 6.7's MLP-3K +2.58 on the same channel; A7 H5 names a nonlinear-bias channel with no
Chapter 6 result. Also B1 (plain-QPSK ISI said "not performed" but isi_complex was run in
Tables 6.6/6.7/9.3-9.5), B2 (Tables 6.6/6.7 "Composite" = size-sweep channel: BPSK, noise
1/gamma, linear MLSE -- not Sec. 6.2.4's), B3 ("two sequence models" -- three), B4-B17 and
C1-C23. Verified: Gomadam-Jafar (Gaussian inputs: AF = DF = EF) and Tsai et al. arXiv
2006.01125 attributions; every recomputed number and parameter count listed in section D.
Nothing applied: the author decides which fixes go in (HANDOVER "Next", item 0). Rule
reminder for the fixes: one branch and PR each; rebuild the PDF; 119 countable pages now,
limit 120, and A2/A4/A5/B2/B17 add text.

### Latest (2026-10-12, pre-submission audit): #173 audited, not merged

The author asked for a last audit before submission, with no merge. Clean rebuild of
fix/combined-171-172: 0 errors, undefined or multiply defined refs/cites, missing glyphs
and overfull boxes (93 underfull lines, all narrow table cells; one harmless fontspec note
on Courier New's Hebrew script tag); BibTeX 0 warnings; 135 PDF / 119 countable pages; all
fonts embedded; no ??, placeholders, LaTeX residue, old appendix letters or revision
language; 53 cited bib entries complete; abstracts and headline numbers consistent (apparent
mismatches were different quantities, e.g. 0.001356 is Table 5.9's 30-trial value). Spell
check (pyspellchecker on the PDF text) found five British forms, fixed. Still open for the
author: title-page date "September 2026" / "ספטמבר 2026" (main.tex lines 330, 364, 462,
491); the pasted reply differs from the committed one in three sentences (committed ones are
correct); merge approval for #173, then mirror republish and closing #171/#172.

### Latest (2026-10-12, combined): #171 and #172 reviewed and combined; awaiting approval

The author asked for draft #171 (another session's independent recheck) and #172 (the
author's patch) to be reviewed and combined in one new PR (#173, branch fix/combined-171-172).
Review of #171 against the data: the 30-trial retention is recorded in the
coded_matched_metrics.py docstring ("stopped once its running means had settled",
matching the author's earlier "cut the trials, the results plateau"); the matched K sweep
is worse with larger K at 0 dB and better from 4 dB up, with K=5 and K=7 both at zero
errors at 16/20 dB (reply wording now says so); block DF and the oracle both record zero
errors in 6,000,000 bits at 24/28/32 dB; professor_feedback.md does end with a
"[Professor's Name]" placeholder. Conflicts: README page-count line (kept the author's
wording), this file (kept both entries), PDF/preview/zips (rebuilt from merged sources).
347 tests pass here (Mamba-2 importable); #171's environment had 343 + 4 skips. Merged
build: 119 countable pages, 0 errors/undefined/overfull hbox or vbox; verifier 678/0.
The author then pasted the reply text to check against the thesis: it equals the committed reply except
for three sentences predating #172 (comment 1 "relay-side MAP", comment 8 "would give your 25,408") and the
K-sweep refinement; the committed versions are the correct ones. Every cited number/label checks out; two
thesis edits added: Sec. 4.3.3 now states the canonical training never seeds PyTorch's initialization
(verified: no torch.manual_seed on that path), and Sec. 5.5.2 says "at all six SNRs" (the longer wording
cost a page). Still 119 countable pages.
The author said to wait for approval: do not merge the combined PR into main, republish
the mirror, or close #171/#172 until the author approves.

### Latest (2026-10-12, author corrections): bit-wise MAP, DF baseline, Transformer count

The author supplied a patch, applied as given: Sec. 4.1.5 now says the BER-optimal
hard-relay target is bit-wise MAP (symbol-wise MAP only for BPSK or a factorized QPSK
posterior; a joint four-class QPSK arg-max minimizes symbol error); Sec. 6.4.1's MMSE
paragraph no longer says beating symbol-wise DF shows the relay uses its window (the
scalar MAP control removes the zero-threshold floor without one); the reply's comment 1
matches, and comment 8 says d_ff 128 gives 26,017 (full model) while Khina's 25,408 is
the two encoder blocks only (609 projection parameters). Counts verified by
instantiating checkpoints/checkpoint_18_transformer_relay.TransformerRelay: d_ff 64 ->
17,697 (blocks 17,088), d_ff 128 -> 26,017 (blocks 25,408), input+output projections
64+545 = 609. README page count now 119 (135 PDF). 119 countable pages; verifier
678/0; 347 tests.

### Latest (2026-10-12, independent audit): review branch prepared

Independent recheck based on main abed374: verifier 678/0; provenance passes;
local tests 343 passed / 4 skipped (Mamba-2 wrapper unavailable), one existing
complex-cast warning. Saved coded trials independently confirm 30/30 wins at
all six SNRs under both destination metrics; unweighted replay differences 0.
Found figure-caption trial-count ambiguity, undisclosed outcome-dependent
30-trial budget, overly strong oracle equality and code-length wording in
the reply, stale README page count and unmarked historical review drafts.
Corrections and the nine-item evidence mapping are on
`fix/khina-independent-audit-20261012`; see
`docs/independent_khina_audit_2026-10-12.md`.
The original October email is not committed; exact original-comment closure
cannot be certified from the paraphrase. No experimental data changed.
Reply remains unsent; canonical exact-training reproduction remains unavailable.
PDF rebuilt: 119 countable / 135 physical pages, 0 errors/undefined/hbox overflows;
Ch. 4 folio 43 has a 6.28pt vbox warning without visible clipping. Changed folios
58–59 visually checked; preview and both bundles regenerated.
The initial publication block was resolved by the author's explicit approval on
2026-10-13 to publish this payload to Gilzuk/relaynet2 as a branch and draft PR.
The review remains a draft and the advisor reply has not been sent.
After this PR merges, republish the generated mirror and pull it in Overleaf.

### Latest (2026-10-12, figures): every thesis figure checked against its data

Asked "has every chart been regenerated?": no figure had been touched since September.
Regenerating the 16 with scripts into a scratch worktree and comparing showed 12 matching
and four out of step: Figs. 5.3-5.5 drawn from earlier runs (5.3, 5.4 printed 20, 10 trials) while Tables
5.8/5.12/5.13 report the committed 100-trial runs; Fig. 6.3 still showing the removed
Rayleigh-hop-2 panel. Worse, Table 5.8's 20 dB soft block-DF cell (C5, #151) showed the
doubled-variance run (0.001376) with a footnote saying Fig. 5.3 plots it; the figure plots
the nominal run (0.002348), and the reply repeated the false claim. Fig. 6.7 had no script;
panel (a) read MLP-169 while the caption says 170, and panel (b) had in fact timed the
169-parameter I/Q relay. Fixed on fix/stale-figures at the author's instruction: figures
redrawn from committed data (no table number changes), Table 5.8 cell back to nominal with
the doubled-variance value footnoted, Fig. 5.3 caption and the 16/20 dB sentence corrected,
Fig. 6.3 single AWGN panel (restyled after the author said it looked wrong: full width, Fig. 6.2's
style, title names the per-symbol fading, caption's 'separates from 2 dB' corrected), new
scripts/plot_e6_complexity_cost.py for 6.7(a) (MLP-170
reference line), caption/text say what 6.7(b) timed (ms), Fig. 5.5 axis says
buffer-readiness budget, Fig. 5.1 title drops "(§7.10)". Reply corrected. 119 countable
pages; verifier 678/0; 347 tests; provenance clean. techContext gotcha 12 records that
figures are outside both checks. Merged as #169 (main 6809399); mirror republished at 4b0e1e1,
thesis.pdf byte-identical.

### Latest (2026-10-12, READMEs): every README and Overleaf guide current; mirror republished

The author asked whether all READMEs in relaynet2 and relaynet2-thesis were updated; they were
not. Fixed in #166 (main c8f7710): root README (Ch. 6 table had stale composite/blind/pilot
wording - now the thesis's numbers, the scalar MAP row and the factorized trellis count; the
Hybrid snippet showed switching on a given SNR - now the fixed 5 dB threshold on the per-axis
power estimate, switch at 6-8 dB; Transformer d_ff 64; cGAN lambda_L1 = 20; Overleaf mirror
row); e6_unknown_channel_results/README.md (described a clean-thesis appendix; now backs
Ch. 6 on main, S2/S4 not reported, October reruns); e6_multi_training_results and
e6_qpsk_rescaled_results marked historical/exploratory; the archive README's stale appendix
reference removed. The relaynet2-thesis README is generated from the template in
scripts/overleaf_project.py: it now carries the AF qualifier, the matched-metric coded
reversal and the factorized trellis, and the mirror was republished at 5b1da55 (only
README.md changed; thesis.pdf byte-identical). thesis_overleaf*.zip and thesis_preview.pdf
were September builds; rebuilt from the current thesis. The mirror's other doc,
thesis/OVERLEAF.md, was also stale (Hebrew font given as Arial; main.tex sets David CLM;
it said no local .sty travels, but main.tex loads the hebrewcal.sty stub since #123), as
was thesis/OVERLEAF_SYNC.md (54 files/22 figures/hebcal.sty; tooling "on
claude/overleaf-sync"; origin/overleaf-dist, last pushed 2026-09-04, presented as the
published state). Fixed in #168 (main c4b6a0c), zips rebuilt, mirror republished at
2a3fd16 (only OVERLEAF.md changed; thesis.pdf byte-identical). techContext and
projectbrief now give the current build (thesis/main.tex via latexmk; the root
thesis_tau.tex is an old variant). Thesis sources unchanged (119 countable pages).
Remaining for the author: as listed in HANDOVER "Next".

### Latest (2026-10-12, final review): page limit restored; review fixes merged

A page-by-page review of the rendered PDF (fix/final-review-pass, #164) found the body at
122 countable pages against the faculty's 120 (#160 had added two; earlier reports quoted the
pdfinfo total, which .clinerules/90-safety.md forbids). Fixed by trimming redundancy where
Chapters 2, 7 and 8 ended with 2-3 lines and deleting the duplicate Table 5.2 commentary:
now 119 countable (folio 1 = PDF p14, folio 119 = PDF p132; 135 PDF pages). Also fixed:
Table 5.13 ran off the page and five tables overflowed (0 overfull boxes now); Sec. 4.2's
leftover sqrt(2) axis rescaling; Transformer d_ff 128 vs 64; cGAN lambda_L1 100 vs 20 (code);
Eq. 2.9 notation; DF closed-form percentages; Table 5.12 caption; "locate the boundary"
wording; appendix letters (no Appendix A) dropped, so the reply cites Appendix 9.x;
revision language ("earlier drafts", "during this review"); markdown-dash lists; bibliography
arXiv IDs and casing. The reply now states the countable page count. Merged as #164 (main
eee7895); mirror republished at 3d45423, thesis.pdf byte-identical. Remaining for the
author: send the reply, Overleaf pull, f174a3b, and the title-page date (September 2026).

### Latest (2026-10-12, final): Khina round closed; documents current; awaiting the author

State: main 1eaeb08 (thesis 138 pages, verifier 678 cells, 347 tests, provenance clean);
mirror relaynet2-thesis 162fb85, thesis.pdf byte-identical. #162 removed the last stale
claim found (Ch. 7 and Ch. 8 listed reliability-weighted decoding as unmeasured). The
tracking documents were brought up to date in one docs PR: HANDOVER (PR numbers, "Next"),
thesis/CHANGELOG.md and RERUN_CHANGELOG.md (October entries), root CHANGELOG.md (framework),
README findings (AF qualifier, coded reversal, factorization), REPRODUCE.md (new runs,
counts, chapter numbers), context.md (points at HANDOVER), OVERLEAF_SYNC.md (publish
identity), HEBREW_ABSTRACT_SYNC.md, cover_letter.md marked historical, techContext (SNR trap
for real noise, provenance dating, metric switch, Hybrid, wrappers, mirror identity),
systemPatterns (new relays, decoder weights), table_provenance.md regenerated.
Next (author): send the reply (thesis/submission/reply_to_khina_2026-10.md, not sent) after
reading the drafted Hebrew-abstract changes; pull once in Overleaf; decide on rewriting
mirror commit f174a3b (authored "Claude"). Nothing remains to implement.

### Latest (2026-10-12, recheck): second point-by-point recheck against Khina's comments

The audit (#158) and reply update (#159) were followed by a second recheck of the
rendered PDF against every sub-request; the remaining gaps are fixed on
`fix/khina-recheck-gaps`: matched destination metric named in Sec. 4.1.5; Ch. 1
contribution 3 states the matched-metric reversal; Sec. 7.1.1 no longer says the
canonical relays average over fading; Sec. 7.6 "BER gap between the model
families"; factorization caveat (square QAM -> two sqrt(M)-ary trellises,
2M^(L/2)) in Fig. 6.7, Sec. 6.5, Sec. 2.6, O2, H5, Appendix; Table 5.11 column is
"Look-ahead" with normalization buffering separated.
Code-vs-text mismatches found and corrected:
- Hybrid: fixed 5 dB threshold (never learned/fitted) against `estimate_snr`, a
  per-axis received-power estimate assuming unit signal power; MLP sub-network
  trained separately at 2/4/6 dB. `hybrid_branch_selection.py` replays the
  canonical Hop-1 draws exactly (64/64 all-DF trials reproduce the published BER)
  -> MLP branch 20/20 axis-blocks at 0-6 dB, 6/20 at 8, 2 at 10, 1 at 12, 0 from
  14: the switch falls between 6 and 8 dB. Verifier `prose:hybrid-branch` (21).
- Sequence-model wrappers hold out 15% (42,473 of 49,968 windows used) and restore
  the lowest-training-loss epoch, no early stopping (Sec. 4.3.3, Table 9.1);
  Appendix G's final-epoch rule is scoped to Chapter 6.
- Appendix B Table 9.1: MLP/Hybrid Adam on PyTorch CPU, VAE CPU; header fixed.
- Test counts: 347 tests in 24 modules (Sec. 4.3.4, Appendix C, README).
Thesis 138 pages; verifier 678 cells; 347 tests; provenance clean. Merged as #160
(main e26361b); mirror republished at 69a3386, thesis.pdf byte-identical.

### Latest (2026-10-12, later): Khina round complete except republish and reply

Merged since the B-phase entry: B2 RQ map (#145), B3 Appendix G + ISI penalty
provenance (#146), B4 equal-budget wording (#147), B5 positioning (#148),
C4 matched coded metrics (#150), C5 Table 39 vs figure (#151), C7 flat Hop-2
noise rerun (#152), C8 training protocol from code (#153), C4b secondary coded
studies with matched metrics (#154, squash-merged so coded_min_size.py keeps its
date). C6 closed without code (no readiness claim remains).

Scientific changes to remember:
- With |h|^2-weighted (matched) decoder metrics, block DF beats the learned relays
  at every SNR on the coded link (30/30 paired trials); the published high-SNR
  learned advantage was a metric artifact. Matched block DF = oracle at 24-32 dB;
  larger K helps; equal-throughput coding wins from 8 dB; rate-adaptation envelope
  favours relay decoding except under tight buffering budgets (100-symbol lock-out
  is structural). Switch: coded_metric.py (CODED_METRIC=matched, CODED_TRIALS).
- Flat controls rerun with 1/(2 gamma) Hop-2 noise: DF/MLP BERs ~halve; below 8 dB
  the unknown-phase MLP trails differential detection by up to 0.0106 at 0 dB
  (exceeds the 0.0036 control target; reported, not tuned).
- Canonical relays are BPSK/AWGN-trained, Adam everywhere; exact reproduction of the
  canonical data is impossible (unseeded torch init, global-RNG channel draws).
Thesis 133 pages; verifier 657 cells; 347 tests. Remaining: republish the mirror,
draft the reply to Khina (HANDOVER.md, steps P and R).

### Latest (2026-10-12): Khina revision round in progress -- see HANDOVER.md

Task chain and resume procedure live in `HANDOVER.md` (repo root). Done: Phase A
(#131-#138), C1 factorized MLSE (#139), C2 scalar MAP relay (#140), C3 AF block
length + conventional AF (#141), mirror published (f174a3b), B0 canonical training
described as implemented (#142), B1 relay-design problem Sec. 4.1.5 (#143).
Thesis 124 pages; verifier 540 cells; 343 tests. Next: B2 (RQ hierarchy + mapping
table). Finding: canonical 7.10 relays are BPSK/AWGN-trained and applied per axis
with no sqrt(2) rescale; the thesis previously claimed fading-marginalized training.

### Latest (2026-10-03): published to relaynet2-thesis (Overleaf source)

`scripts/overleaf_sync.py --repo` published thesis/ at 49064de (#127 + #128)
to Gilzuk/relaynet2-thesis. The 2026-09-18 Overleaf-side commit only re-added
the eight superseded `_ch*.tex` drafts (not included by main.tex); the
regenerated tree drops them again, so nothing from Overleaf needed porting.
At the author's request every Claude-authored commit in relaynet2-thesis
(main and the two overleaf-2026-09-* branches) was rewritten to
"Gil Zukerman <gil.zukerman@gmail.com>" and force-pushed; content unchanged,
main now be5ec32. Consequences: (1) a container clone must not keep an old
local `overleaf-dist` -- delete it so ensure_branch() re-adopts thesis-repo/main;
(2) Overleaf's GitHub link last synced a pre-rewrite commit, so its next pull
may need Menu -> Sync -> GitHub -> Unlink, relink, pull (no Overleaf edits
exist). Set `git config user.name/user.email` to the author before publishing so
generated commits are not authored by the agent. The `overleaf-dist` mirror on
origin (8ed4228) predates this and was not updated.
Check: a clean checkout of relaynet2-thesis main builds with latexmk -xelatex
to 121 pages, no undefined references, text identical to the shipped thesis.pdf.
Plan: finish the review in relaynet2, republish after each merge, and pull
once in Overleaf at the end.


### Latest (2026-10-03): exact I/Q MLSE factorization + scope wording patch

Author-supplied patch applied: new ch02 paragraph `sec:iq-mlse-factorization`
(for real taps and circular AWGN, joint QPSK MLSE splits exactly into two binary
trellises, 2^{L+1} vs 2*4^L multiplications per symbol); ch07 cost convention,
crossover and tbl:joint-memory caption now say the 2M^L count is the implemented
joint trellis, not a lower bound (factorized crossover L~5.70, 256 vs 208 at
L=7); pilot-sweep prose reframed as a measured plug-in LS-MLSE crossover, not
an estimation-variance cliff; ch03/ch09 no longer claim the two studies measure
a common boundary or distance; ch04 equal-parameter sentence rewritten;
frontmatter, Hebrew abstract, ch08 and appendix aligned. "Retrained for each
tap count" checked against joint_latency_memory.py / joint_memory_precision.py
(train_mlp per (L, window, seed)). verify_thesis_tables.py: pilot-sweep regexes
follow the new wording; E6partial floor 13->12 (10-pilot sentence no longer
restates the MLP reference). Checks: 525 cells, 0 inconsistencies; provenance
audit clean; thesis/main.pdf rebuilt at 121 pages (was 120); no undefined
references. No numbers or data changed.


### Latest (2026-10-03): pre-submission theory-review fix patch

A read-only theory review against standard references (Proakis & Salehi,
Goldsmith, Forney 1972, BCJR, Laneman 2004, Kay, UAT literature) found no
critical formula errors; seven wording/citation fixes were applied:
(1) the Rayleigh BPSK closed-form pinpoint `Eq.~14-4-15` (older solo-Proakis
numbering) now cites 5th-edition Ch.~13; (2) the universal-approximation
sentence now attributes sigmoidal/bounded-nonconstant/non-polynomial activations
to Cybenko/Hornik/Leshno-1993 respectively, with a new `Leshno1993UAT` bib
entry; (3) tbl:table41's AF/DF zero-buffer row is qualified: it describes the
ideal symbol-wise rule, while the implemented AF block-empirical gain is not
symbol-causal; (4) ch04's equal-parameter claim softened to "raw
learnable-parameter count as a first-order explanation"; (5) the pilot-budget
appendix heading now says "between twenty and ten pilots, severe degradation at
five"; (6) ch07's 64-operation Viterbi figure now states its counting
convention (8 branch metrics x ~8 ops, broader than the 2M^L MAC convention of
sec:joint-latency-memory); (7) the Mamba "more expressive than Wiener/matched
filter" claim reworded to "more flexible than a fixed low-order linear filter".

Checks: verify_thesis_tables.py all cells match; provenance audit clean;
`latexmk -xelatex` rebuilt thesis/main.pdf at 120 pages (unchanged), no
undefined citations. No simulation data or committed numbers changed.


### Latest (2026-09-17): professor handover PR #123

The final submission-readiness pass and bounded fixes are on
`codex_professor_handover`, opened as [PR #123](https://github.com/Gilzuk/relaynet2/pull/123).
The manuscript aligns claims with measured conditions, fixes theory/reference
issues, regenerates figures and outputs, and includes the review report and
reusable fix-guidelines prompt. The composite-AF comparison is the only newly
rerun result; historical arrays remain preserved.

GitHub CI initially caught two portability defects in the new validation
provenance tests: mixed historical source line endings and overly strict
cross-SciPy interval equality. Fingerprints now hash LF-canonical source bytes,
and the confidence-interval check uses a tight numeric tolerance. Code commit
`6e1765d` passed GitHub CI (run 490); local validation is 299 tests, 526 table
cells with 0 inconsistencies, and a clean provenance audit. The manuscript and
clean Overleaf bundle both built to 120 pages. The branch also includes the
refreshed generated provenance ledger and this status update.

### Latest (2026-09-15): final consistency rerun and manuscript fixes

Applied the final theory/provenance review on branch `codex_final_consistency`.
The AWGN text and channel comments now use the implemented standard (N_0/2)
per-real-dimension convention; `ComplexAWGNChannel` was corrected so its total
I+Q noise power is (E_s/N_0), with real/complex regression tests.  The
historical E6 Viterbi array remains unchanged.  A current-protocol AWGN rerun
is stored as `codex_viterbi_consistency_awgn.npy` with a JSON manifest; the
corrected 8 dB means are 0.00137 (genie CSI) and 0.00148 (200-pilot LS), and
zero-error high-SNR points are reported as censored rather than as zero BER.

The original E6 figure was regenerated from the corrected artifact with open
markers/arrows labelled “insufficient data”; PNG output is 300 dpi and a vector
PDF is emitted alongside it.  The E6 table and verifier now use the prefixed
rerun, while the old result remains auditable.  Mamba-2, QPSK, and coded-relay
claims were narrowed to the conditions actually measured, and the Divsalar--
Simon DOI was corrected to `10.1109/26.48887`.

Checks: `pytest tests/` 263 passed; `verify_thesis_tables.py` 527 cells / 0
inconsistencies; provenance audit clean after registry update.  `latexmk`
could not run because no TeX toolchain is installed on this host, so the
committed manuscript PDF was not regenerated here; Overleaf/CI must rebuild it.

### Latest (2026-09-05): reviewer-panel fixes; Future Work item 4 closed at QPSK

Acted on four items from the full reviewer panel. All are thesis text; no
simulation was re-run and no committed datum changed.

1. **The BCJR result is written in.** New Section `sec:bcjr-benchmark` in Ch.6
   with `tbl:bcjr-benchmark` (6 SNRs, Viterbi vs BCJR, paired CIs) and the two
   gating controls. Appendix F's "that benchmark remains open" and Ch.7's
   Future Work item 4 are rewritten as closed at QPSK, explicitly still open at
   BPSK.
2. **The Gray-map claim is corrected from "small" to exactly zero**, in both
   Ch.6 and Ch.7, with the I/Q factorisation argument that makes it structural
   rather than empirical.
3. **`tbl:table39`'s footnote figures are now verified.** The reviewer item
   asked to move 0.001376 into the table body; on inspection that was the wrong
   fix — the corrected figure comes from `coded_soft_df_calibration.py`, a
   different run, so promoting it would present a sweep output as the main
   run's measurement. The real defect was that both footnote numbers had *no*
   verifier check and *no* provenance row. Both now exist.
4. **The abstract states the bounded H5 claim**: the relay does not beat a
   model-aware receiver given the model, and is not shown to.

Verifier: 511 -> 523 cells. Two new checks (`tbl:bcjr-benchmark`,
`prose:soft-df-calibration`), both negative-tested — mutating the 20 dB BCJR
cell and the footnote's corrected figure each produced a MISMATCH. The
`tbl:bcjr-benchmark` check was caught vacuous on first write (0 cells, the
coverage floor fired) because the new table is a `tabular`, not a `longtable`;
fixed to use `tabular_body`.

`coded_soft_df_calibration.py` registered in `provenance_audit.py`.

**Page count 132 -> 133**, the wrong direction: the overage against the 120
limit is now 13 pages.

223 tests, verifier 523/0, provenance clean, 0 errors, Undefined References:
None. PDF rebuilt in the same commit.

### Earlier (2026-09-05): the BCJR benchmark is measured — the margin does not change

Future Work item 4 is answered on the measurement side. `qpsk_bcjr_benchmark.py`
-> `results/qpsk_bcjr_benchmark.json`, detector in `relaynet/relays/bcjr.py`,
seven tests in `tests/test_bcjr_qpsk.py`, registered in `provenance_audit.py`.
Full chronology in `docs/research/bcjr-benchmark-log.md`.

Controls ran first and passed: fading removed, BCJR and Viterbi agree (8 dB
0.021424 vs 0.021764, diff +0.00034 ± 0.00016; 20 dB both exactly zero); ISI
removed, the BER-optimal rule reduces to the per-axis slicer on all 10,000
symbols.

BCJR is never worse, as optimality requires, but the gain vanishes with SNR:
4.42% relative at 0 dB, 2.43% at 8 dB, and by 16 dB the 95% interval on the
paired per-trial difference includes zero. At 20 dB the trellis moves 0.000127
to 0.000126 against the MLP's 0.0508. **No ordering in Chapter 7 changes.** The
unresolvable range above 16 dB is the minimum-detectable-difference limit
Checkpoint 1 required be stated in advance, and it is reported as a bound.

Unplanned finding, stronger than what Chapter 7 claims: on this channel
**bit-MAP and symbol-MAP are the same detector, exactly**. Real taps and a real
fading magnitude split `y = g(h*x)+v` into two independent real ISI channels, so
the symbol posterior factorises as `P(b0)P(b1)` — verified to 5.6e-16. The
chapter calls the Gray-map effect small (1.073 vs 1.090 bits per symbol error);
it is zero, structurally. Found because a test asserted the two rules would
differ and failed: the assertion was wrong, not the code.

Open: BPSK is not measured (the factorisation argument implies the same answer,
but implication is not measurement), and nothing is written into the thesis —
closing Future Work item 4 in the text needs a negative-tested verifier check
for any number that lands there.

### Earlier (2026-09-05): verified literature folded into Ch.2 and Ch.7

The seven CI-verified sources from the BCJR research produced two thesis edits.
Both are grounded in verified published statements, not in search summaries.

1. **Chapter 2 gains the BCJRNet thread** (`sec:prior-work-in-deep-learning...`).
   Tsai et al. 2020, Karanov et al. 2024 and Chen et al. 2024 put the learned
   component *inside* an optimal detector. Chen et al. report neural-aided BCJR
   beating conventional BCJR under imperfect channel knowledge — the same
   boundary this thesis draws in Ch.7, so it corroborates H5's honest reading.
   The paragraph also states plainly that this literature benchmarks against
   BCJR while this thesis benchmarks against MLSE only, pointing at
   `sec:future-work`.
2. **Chapter 7's constant-cost claim is scoped.** Rozenfeld et al. 2024 report
   that neural equalizers are often parameterized heavily enough to reach
   complexity comparable to or larger than the trellis they replace. As a
   blanket claim about learned equalizers, constant cost is therefore not safe;
   it survives for this relay at 170--193 parameters, and the text now says so.
   This narrows a claim rather than widening one.

Four `@misc` arXiv entries added to `references.bib` with authors and titles
taken from the verified records, not from memory.

Checks: 132 pages unchanged, 0 errors, `Undefined References: None`, no `[?]`
in the rendered PDF, verifier 509/0 (including `consistency:proof-copies`),
210 tests, provenance clean. PDF rebuilt and committed in the same commit.

No numerical result, table value or figure changed.

### Earlier (2026-09-04): prose cleanup from the humanizer/reviewer passes

Mechanical items only, from running the two newly installed plugin skills over
the thesis (their instructions followed from disk; the plugins themselves do not
load until a new session). No result, table, figure or conclusion touched.

- `serves as` -> `is` in 5 places (ch03 x2, ch04 x3).
- The `not merely ...` construction appeared 5 times, 4 of them in ch07 and two
  of those making the same point about the asymptote. Four rephrased; ch07:386
  ("do not merely lose, they fail") kept, since it is the one doing real work.
- `16QAM` -> `16-QAM` in `tbl:table44` (10 occurrences). `e35d9b7` had
  introduced the unhyphenated form against 134 hyphenated uses elsewhere.
- ch07's complexity paragraph already invoked reduced-state equalizers; it now
  carries the `EyuboqluQureshi1988RSSE` citation and says plainly that those
  methods are not benchmarked, so full Viterbi is the conservative comparator
  and the reduced-state middle ground is unmeasured. This states scope; it adds
  no scientific claim.

The first humanizer scan was wrong and was redone: it counted text inside
`%`-comments and `\REV{}`/`\AK{}` bodies, flagging a "valuable" that sits in a
commented-out line whose supervisor query had already been answered beneath it.
The corrected scan strips comments and annotation bodies first.

Verification: 132 pages (unchanged), 0 errors, Undefined References: None,
verifier 509/0 (the table relabel did not disturb any checked cell), provenance
clean, 210 tests pass. PDF rebuilt in the same commit; bundles and
`overleaf-dist` regenerated so no derived artefact lags.### Earlier (2026-09-05): BCJR benchmark research — Phase 1 done, Phase 2 blocked

Started the `deep-research` pipeline on the thesis's own Future Work item 4 (a
BER-optimal BCJR/APP benchmark for the unknown-ISI channel). Tracked in
`docs/research/bcjr-benchmark-log.md`, one dated entry per session.

Phase 1 (scoping) complete: RQ scoped from the author's own text rather than
generated, FINER scored with Novelty deliberately **low** (BCJR is Bahl et al.
1974 — completeness work, not a contribution), methodology blueprint written
against this repo's existing validity standards, Devil's Advocate checkpoint
PASS with one accepted scope revision (state the minimum detectable difference
before running, since at BER ~1e-4 the MAP-vs-ML gap may be smaller than the
CI). The blueprint leads with the trap that already caught this thesis once:
build the BCJR from the taps alone on a per-symbol-fading channel and it will
reproduce the withdrawn-QPSK error and look like a finding. Run the
fading-removed control first.

Phase 2 (literature) **cannot complete here.** `WebSearch` works; every
verification route is refused by the egress proxy — arxiv.org, wikipedia,
api.semanticscholar.org, api.crossref.org all 403 on CONNECT. The skill's rule
is that an unconfirmable source is a FAIL, not an "uncertain", so five
candidate papers are recorded UNVERIFIED and marked do-not-cite.

One finding survives non-verification, being about expectations rather than the
world: four independent search results converge on neural detectors being
benchmarked against BCJR as normal practice in this literature. That raises
Future Work item 4 from thesis completeness to something an examiner in the
area may actively expect.

Nothing in the thesis changed.
### Earlier (2026-09-04): merged main; rebuilt the PDF it left stale

`main` had moved to `3893abc` (PR #63, plus `e35d9b7` "fixing compilation errors
in latex"). Merged it into the Overleaf branch. Three consequences:

1. **`thesis/main.pdf` was lagging its sources.** `e35d9b7` edited
   `appendices.tex`, `ch05_experiments.tex` and `main.tex` without rebuilding —
   the committed PDF still rendered the old `tbl:table44` MCS labels. Rebuilt
   and committed here: 132 pages, unchanged; 0 errors, 0 undefined references.
   Numbers are untouched — the edit was formatting only (`QPSK 1/2` →
   `QPSK $\frac{1}{2}$`, `16-QAM` → `16QAM`), and the verifier still reads
   509/0.
2. **`\usepackage{hebcal}` is now commented out**, so `hebcal.sty` no longer
   travels with the Overleaf project — the generator discovered that by itself
   and the project dropped to 54 files. `OVERLEAF.md`'s note about the stub was
   corrected to match.
3. **Two tests failed and were rewritten.** They asserted "hebcal.sty is
   discovered", pinning a fact about the document rather than the behaviour they
   existed to protect. Discovery is now tested against synthetic sources —
   including that a commented-out `\usepackage` is *not* discovered, the exact
   case that arose. 210 passing.

Flagged, not changed: `e35d9b7` also wrote `16QAM` in `tbl:table44` where the
other 134 occurrences in the thesis read `16-QAM`. Almost certainly incidental
to a compilation fix, but it is the author's text, so it is reported rather than
reverted.

### Earlier (2026-09-04): Overleaf sync publishes the document, not the directory

`git subtree push --prefix=thesis overleaf master` — the sync this repo
documented — put the whole working trail into the authoring surface: the
superseded `chapters/_ch0*.tex` drafts, the two review-response appendices
`main.tex` no longer includes, every `.aux`/`.log`/`.bbl`/`main.pdf`,
`CHANGELOG.md`, `RERUN_CHANGELOG.md`, `ak_comments.json`, `submission/`, and the
inline `\REV{...}` fix records. It is replaced by a sync that publishes the
*document*.

- `scripts/overleaf_project.py` is now the single definition of what the project
  is: the transitive closure of `main.tex` — 12 chapters, 22 figures,
  `references.bib`, 16 fonts, `hebcal.sty`, `OVERLEAF.md`, 54 files. Both the
  zips and the git sync consume it, so they cannot disagree.
- `scripts/overleaf_sync.py` rebuilds a generated branch `overleaf-dist` whose
  **root is the Overleaf project root**, annotations stripped, and pushes it to
  `overleaf/master`. One commit per publish, naming the `thesis/` commit it came
  from. The branch is a build output: regenerated in full each run, never edited
  by hand, never merged into `main`, absent from a fresh clone until
  `make overleaf-sync`.
- The sync is **one-way** — stripping is lossy, so Overleaf-side edits cannot be
  replayed into `thesis/` automatically. `--push` therefore refuses when the
  remote carries commits the branch lacks and prints them; `make overleaf-pull`
  now reports those instead of pretending to merge. Both paths were exercised
  against a local bare repo standing in for Overleaf: first publish succeeds, a
  simulated Overleaf edit blocks the next push, `--force` overrides.
- `make bundles` output is now **deterministic** (fixed entry timestamps, stable
  order). Staging gave every file a fresh mtime, which zip records, so a rebuild
  that changed nothing still wrote different bytes and put another 4.7 MB blob
  into history.

Verification: the branch was extracted with `git archive` into an empty
directory and compiled — 0 errors, 0 undefined references, 132 pages,
**text-identical to `thesis/main.pdf`**; likewise the deterministic clean zip.
Suite 205 passed, verifier 509/0, audit clean. No `.tex` or figure changed, so
no PDF rebuild.

Second publish route added (2026-09-04): Overleaf projects have no branches, so
besides Overleaf's own git remote (`overleaf-dist:master`) the sync can now
publish to a **dedicated GitHub repository whose root is the project**
(`--repo` / `make overleaf-repo`, pushing `overleaf-dist:main` to a
`thesis-repo` remote), which Overleaf links through Menu -> GitHub. Both routes
share one code path and the same refuse-to-clobber guard — which matters more on
the repo route, since Overleaf's GitHub integration pushes editor changes back
into that repository. Both were exercised against local bare repos: first
publish into an empty target, refusal when the target carried an unseen commit,
`--force` override, and no regression on the original Overleaf path.

**Published (2026-09-04):** the user created `Gilzuk/relaynet2-thesis` and it
now holds the project at `main` (`8ed4228`, 55 files, identical commit to
`overleaf-dist`). GitHub's auto-init README made the first publish a
`--force` — the guard refused the plain push, exactly as designed, over an
18-byte `# relaynet2-thesis` stub. Subsequent publishes fast-forward.
Verified by cloning the published repo into an empty directory and compiling
it: 0 errors, 0 undefined references, 132 pages, text-identical to
`thesis/main.pdf`.

The generated project now carries a `README.md` at its root (55 files, up from
54) saying it is generated, that `thesis/` in `Gilzuk/relaynet2` is the source
of truth, and that direct edits are overwritten — the failure mode the one-way
design exists to prevent, stated where someone landing on the repo will see it.
Remaining manual step: link the repo in Overleaf (Menu -> GitHub).

Branch layout: this tooling lives on **`claude/overleaf-sync`**, not on the
thesis branch — `claude/porting-md-file-l6xzsr` is reset back to `main` and
carries no unique commits. The generated `overleaf-dist` is mirrored to
`origin` as well (`make overleaf-mirror`, or `--origin --push` for both
remotes), so the published state is visible from GitHub without Overleaf
credentials; its history is append-only, so those pushes fast-forward.

Cannot be exercised here: `git.overleaf.com` is a policy denial in this
container's egress proxy, so the push to the real project
(`git.overleaf.com/69cd8f24043dbf2a2982370`, remote already configured) must run
on a machine with Overleaf git credentials.

### Earlier (2026-09-03): Overleaf bundles regenerated; both were broken

`make bundles` output is committed again, and two defects that made the
committed bundles unusable are fixed at the generator rather than in the zips.

1. **The bundles could not compile.** `scripts/build_bundles.py` hardcoded
   `hebrewcal.sty` in its list of extras. `main.tex` was switched to
   `\usepackage{hebcal}` at some point, so every bundle produced after that
   shipped a style file its own `main.tex` does not load and omitted the one it
   does. The extras list is now derived from the sources: any `\usepackage`d
   name for which `thesis/<name>.sty` exists travels with the bundle, and the
   build raises if a discovered `.sty` is missing from the finished zip.
2. **The submission copy rendered differently from the thesis.** `strip_rev`
   unconditionally swallowed the whitespace after each `\REV{...}` it removed.
   For an annotation on its own line that is right; for one used *inline* it
   closed the gap between two sentences ("...(Chapter 6).These additional..."),
   so `thesis_overleaf_clean.zip` — the copy that would be submitted — differed
   from `thesis/main.pdf` in 99 places. The swallow now applies only when the
   annotation occupied the whole line. Six regression tests in
   `tests/test_strip_rev_spacing.py`; verified that they fail against the old
   stripper.

Verification: both zips were extracted into empty directories outside the repo
and compiled with `latexmk -xelatex`. Both build with **0 errors and 0 undefined
references**, at 132 pages, and both now render **text-identical** to
`thesis/main.pdf`. Suite 194 passed, verifier 509/0, audit clean. No `.tex` or
figure changed, so no PDF rebuild.

Still true: the Overleaf *mirror* is a separate matter from the bundles — no
`overleaf` git remote is configured in this container, so `make overleaf-push`
cannot be run from here.

### Earlier (2026-09-03): first-error bit budget unified to one adaptive rule

`e6_sim_ported.py`'s per-SNR cap split (`FIRST_ERROR_MAX_BITS_BY_SNR`: 1G at
16 dB, 10G at 18/20 dB) is gone. Every first-error SNR now stops at the
adaptive budget 10 × (bits to first error), limited by a single hard ceiling
`FIRST_ERROR_MAX_BITS = 10_000_000_000` per run. No committed number moves:
the 16 dB run stopped at 334M bits (first error at 33.4M, extended tenfold),
so the old 1G ceiling never bound and the run is bit-identical under the new
one; 18/20 dB already used 10G. `provenance_audit.py`'s reviewed-stale entry
for the pair documents this. Persisted metadata key changed:
`first_error_max_bits_by_snr` / `first_error_default_max_bits` →
`first_error_max_bits`. Verifier 509/0, audit clean; Python-only, no PDF
rebuild.

### Earlier (2026-09-03): four load-bearing items audited; three fixes landed

Independent re-verification of the four items flagged for human review (Ch.7
posterior-mean equation, the withdrawn QPSK result, the MMSE monotonicity
argument, the MAP/MLSE correction). All four are sound at their core; three
defects surfaced and were fixed:

1. **Stale figure caption** (`fig:figE6qpsk`): still stated the *withdrawn*
   "MLP below genie-CSI Viterbi" claim, contradicting the corrected table and
   prose around it. Rewritten: MLP separates below the taps-only trellis; the
   genie-CSI trellis leads everywhere.
2. **Unprovenanced control SERs** (ch07, sec:qpsk-unknown-channel): the three
   20 dB controls (0.184 / 0.000 / 0.022) came from an ad-hoc uncommitted run
   and were internally inconsistent with the published genie BER (0.0001).
   Root cause found: `ComplexISIRayleighChannel.__init__` normalizes its taps
   argument **in place** (np.asarray does not copy), so construction order
   decides whether a trellis built from the shared `H_ISI` sees normalized or
   raw taps — the ad-hoc run built the trellis first (raw taps → SER 0.184),
   the published table builds the channel first (normalized → 0.113). New
   committed script `qpsk_trellis_controls.py` reruns the controls under the
   exact table configuration with explicit normalization; results in
   `results/qpsk_trellis_controls.json` (taps-only faded 0.113, fading removed
   0.000, genie 0.0003), registered in `provenance_audit.py`, guarded by new
   verifier check `prose:qpsk-controls` (verifier now 509 cells / 0
   inconsistencies). Prose updated to the reproducible figures. The taps-only
   value now agrees exactly with `results/qpsk_error_decomposition.json`.
3. **"symbol-MAP" wording** (Appendix F, headline-claim verification): the
   BER-optimal comparator is bit-wise MAP (per-bit marginals of BCJR/APP
   posteriors); symbol-MAP coincides with it only for BPSK. Reworded; the
   argument's conclusion is unchanged.

Items verified with NO defect: the posterior-mean equation (exact, including
the zero-forcing conditional-variance form and the fading-mixture caveat) and
the MMSE non-monotonicity argument (all table+prose numbers reproduce from
committed JSON; N=5 BER beats N=3 at every sampled SNR, so the worst-target
penalty inversion is genuinely an interpolation artefact).

### Latest (2026-08-28): first-error cap policy updated for 18/20 dB

Updated `e6_sim_ported.py` so the first-error runs at 18 dB and 20 dB now use a
10G-bit cap and run until first failure or that cap. The configuration is now
explicit per-SNR (`FIRST_ERROR_MAX_BITS_BY_SNR`) and persisted in the saved
metadata (`first_error_max_bits_by_snr`), replacing the old single global
100M-bit cap assumption.

### Latest (2026-08-28): 16 dB 100-trial first-error rerun

Reran the 16 dB MLP first-error measurement over 100 independent trials with a
1G-bit cap per trial. All trials observed an error: mean reciprocal
waiting-time BER was $1.61\times10^{-7}$ (95% CI $\pm5.60\times10^{-8}$);
mean stopping time was 20.5M bits and median 14.3M bits. Updated
`thesis/chapters/ch07_unknown_and_mismatch_channels.tex` and rebuilt
`thesis/main.pdf` with `latexmk -xelatex` to 130 pages. The current PR contains
the updated table and first-error methodology note.

### Previous (2026-08-28): adaptive-bit E6 figures synchronized

Verified that `e6_multi_training_results/e6_sim_ported_results.npy` contains the
SNR-adaptive bit-budget and first-error metadata introduced by PR #41. The five
regenerated root figures were synchronized into `thesis/results/` so the figures
embedded by the thesis now use the same latest data. The thesis was rebuilt with
`latexmk -xelatex` after installing the required TeX packages; `thesis/main.pdf`
now reflects the synchronized figures and is 130 pages.

### Previous (2026-08-28): N_TRAIN=3 multi-seed robustness study — figures, comparison plot, PDF rebuilt

Addressed reviewer concern that "training was done only once" (single seed). Across all 5 MLP
experiment scripts (`e6_sim_ported.py`, `e6_flat_ported.py`, `e6_composite_ported.py`,
`e6_blind_ported.py`, `e6_partial_ported.py`), added `N_TRAIN=3` independent training seeds
and pooled `N_TRAIN × N_TRIALS` columns into the result arrays (total: 30 MC columns for SIM
and FLAT, 150 for BLIND/PARTIAL at 50 trials each). All 5 runs completed; results stored in
`e6_multi_training_results/*.npy`.

**Thesis ch07 updated** (`thesis/chapters/ch07_unknown_and_mismatch_channels.tex`):
- Trials bullet documents the N_TRAIN=3 pooling
- `tbl:tableE6flat` caption and 6 BER values refreshed
- `tbl:tableE6` ISI BER values refreshed
- 5 conclusion paragraphs each gained a cross-seed robustness sentence

**Figures regenerated** from the N_TRAIN=3 `.npy` results via `plot_e6_figures.py`:
- `results/e6_unknown_channel.png`
- `results/e6_composite.png`
- `results/e6_blind.png`
- `results/e6_partial_pilot_budget_sweep.png`
- `results/e6_partial_short_blocks_overhead.png`

**New comparison figure** (`e6_multi_training_results/e6_seed_comparison.png`) generated by
`plot_e6_seed_comparison.py`, showing overlaid BER curves for 1 vs 3 training seeds on
S1: ISI→AWGN, demonstrating CI tightening (e.g., ±0.000173 → ±0.000164 at 8 dB).

**PDF rebuilt**: `thesis/main.pdf` is 130 pages after merging origin/main (kissing-figure fix
from PR #40 included). Branch state: `copilot/fix-bug-in-data-processing`.

### Latest (2026-08-27): fixed the one kissing-figure pair in Chapter 6 (merged from main)

Audited compiled Chapter 6 for "kissing" figures — consecutive floats landing
back-to-back with no body text between them. **Note the file-name trap:**
compiled Chapter 6 is `thesis/chapters/ch07_unknown_and_mismatch_channels.tex`;
`ch06_experiments_extension_Higher_Order_Modulation.tex` exists but is NOT
`\include`d in `main.tex`, so editing it changes nothing.

Exactly one kissing pair existed: old Figures 6.7 (per-symbol cost) and 6.8
(measured inference time) were two adjacent `figure` environments declared after
the chapter's final paragraph, so they floated onto a page of their own with
zero body text. Merged them back into one two-panel figure; moved above the
"Measured inference time" paragraph. PDF stays at 128 pages — this was a layout
fix, not a page-saving one.

### Latest (2026-08-26): removed near-empty pages + stripped cGAN re-run commentary

Cleaned up three layout/text issues in the thesis front matter and early chapters.
First, reduced `\cftbeforechapskip` in `thesis/main.tex` from 6pt to 2pt, which
pulled the table of contents back to a single compact block instead of leaving an
almost-empty spill page. Second, tightened the live abstract wording in
`thesis/chapters/frontmatter.tex` and the closing sentence of
`thesis/chapters/ch03_objectives.tex`, which removed the abstract continuation
page and the one-word spill page at the end of Chapter 3 without changing any
claim or result. Third, removed stale cGAN re-run commentary from the thesis
text: deleted old commented-out abstract drafts in `frontmatter.tex` and removed
the cGAN re-run/exclusion explanations from the relevant prose/captions in
`thesis/chapters/ch05_experiments.tex` and
`thesis/chapters/ch06_experiments_extension_Higher_Order_Modulation.tex`.

Rebuilt `thesis/main.pdf` with `latexmk -xelatex`; the PDF now has 125 pages
(down from 128 after the theory-wording pass, and from 127 immediately before
the final tightening in this session). Spot-check via text extraction confirms
the previous almost-empty pages are gone: the abstract now fits on one page,
the contents no longer leaves a one-line spill page, and Chapter 3 no longer
pushes a single trailing word to the next page.

### Latest (2026-08-26): textbook-theory wording audit applied to thesis chapters

Applied a narrow theory-text correction pass against standard textbook framing,
limited to the passages that had overclaimed beyond the canonical model.
Updated `thesis/chapters/ch01_introduction.tex`, `frontmatter.tex`,
`ch04_methods.tex`, `ch08_discussion.tex`, and the legacy mirror
`_ch06_discussion.tex` to do four things only: (1) replace the incorrect
windowed-Bayes-denoiser claim with the single-observation posterior mean
`tanh(y_i/\sigma^2)` appropriate to the memoryless canonical model; (2) narrow
"hard slicing is optimal" to the MAP symbol decision / optimal hard
symbol-regenerating DF rule under the matched uncoded setting; (3) replace the
QPSK shorthand `sign(y_R[i])` with componentwise Gray demodulation/remodulation
after coherent equalization; and (4) harmonize the CSI front-end terminology to
"one-tap coherent equalization" instead of mixing that operation with claims
that "no equalization is involved."

Also added an explicit repository rule in `.clinerules/00-general.md`: theory
claims, equations, and terminology should be checked against standard textbooks
or primary sources, and the wording should be narrowed to the conditions those
sources actually support. Rebuilt `thesis/main.pdf` with `latexmk -xelatex`;
the PDF now reflects these source edits and moved from 127 to 128 pages.

## CURRENT STATE: merged to main (PRs #25, #26, #27); thesis at 125 pages, five over target

`main` is at `8a4306a`. Three PRs merged on 2026-08-25: #25 (`85c44a5`, the
100-trial re-run and the Ch2/Ch4 additions), #26 (`0627cd4`, records and the
PDF-tracks-sources rule), #27 (`8a4306a`, evidence corrections, objectives,
citations, one figure merge).

**120 pages is the requirement for final review, and the thesis is at 125.**
This was briefly misrecorded as "the cap is retired" after the author said
"124 is ok" — that was tolerance for a work-in-progress build, corrected the
same day. Closing the five-page gap is outstanding work, and what to cut is
the author's decision because it touches what the thesis argues.

**Do not re-attempt these page-reduction routes; each was measured at zero.**
Prose edits reflow and save nothing. Merging Tables 5.4+5.9 saves nothing and
pushes the table past the right margin. The equation list is already absent
(`\listoflistequations` is commented out in `main.tex:380`, and no `main.equ`
is generated — only 49 dead `\addcontentsline{equ}` calls remain in the
sources). Font, spacing and margins are already at the thesis format spec
(12 pt, `\onehalfspacing`, 3.5 cm binding edge / 2.5 cm elsewhere) and must
not be changed to gain pages, since the 120 limit is defined against that
layout.

**What does work: merging figures**, because a figure holds fixed vertical
space that text cannot reflow into. Combining Figures 6.5 and 6.6 recovered
one page (`14bd1a3`). That route is now largely exhausted: of three
candidates, 6.8+6.9 recovered zero and was reverted, and 6.2+6.3 was rejected
because each figure sits beneath its own results table. The remaining five
pages would have to come from cutting §2.6 Channel Coding (4 pages) or §2.4
Sequence Models (3 pages).

**Two traps that cost real time this session.** (1) The container reset four
times, silently reverting the working tree to `8273c82` while leaving edits in
place; two page-count measurements were taken on the wrong tree and reported
before the reset was noticed. **Check `git rev-parse HEAD` before trusting any
build measurement.** All commits were safe on the remote every time. (2)
`subcaption` is loaded but unusable — it errors under `bidi`, which must load
last for the Hebrew abstract. Use `minipage` for side-by-side figures.

**The 120-page target still stands, and the thesis is currently 5 over it.**
This was briefly misrecorded here as "the cap is retired" after the author said
"124 is ok" — that was tolerance for work in progress, not a new target. The
author corrected it the same day: **120 pages is the requirement for final
review.** At 125 the document is over budget by exactly this session's two
additions, Chapter 2's channel-coding background (+4) and Chapter 4's per-axis
paragraph (+1). Closing the gap is outstanding work and the decision about what
to cut belongs to the author, since it touches what the thesis argues.

### Latest (2026-08-25): 100-trial re-run of the coded family + Ch2 coding background

**Branch policy settled.** `clean-thesis` is gone from all live guidance.
`CLAUDE.md`, `.clinerules/90-safety.md`, `.clinerules/00-general.md` and
`.github/skills/code-review/SKILL.md` now say the same thing: branch off `main`,
PR back into `main`. Remaining `clean-thesis` mentions in this file and in
`progress.md` are historical journal entries, marked superseded in place — not
guidance, and not defects to "fix". The conflict note further down this file is
one of them.

**Re-ran the whole coded family at 100 trials** (author's instruction: update
only where the delta exceeds 5%). Regenerated `coded_reliable_regime`,
`coded_soft_decision`, `coded_rate_adaptation`, `coded_latency_capacity`,
`coded_k_sweep_qpsk`, `coded_k_sweep_qam16`, `coded_learned_relay`,
`coded_mamba_relay`, `coded_latency_throughput`. Tables 5.4, 5.7, 5.9, 40, 42,
43 and the K-sweep prose updated. **Verifier: 361 cells, 2 inconsistencies**
(both 5.5e-07 rounding artifacts at `tbl:table44` 20 dB — 0.0010925 and
0.00070345 round half-up to the published 0.001093 and 0.000704, so the
published cells are correct as printed and should NOT be "fixed"). pytest 159
passed.

**Same unseeded-RNG bug found in three more scripts** (`coded_k_sweep_qpsk`,
`coded_k_sweep_qam16`, `coded_mamba_relay`): `rayleigh_fading_channel()` draws
from the global `np.random`, so `np.random.seed(seed % (2**31))` must follow
every `np.random.default_rng(seed)`. That is now nine scripts carrying this fix.
**Check any new script for it before trusting a re-run.**

**Table 41 now reports two machines, deliberately.** Its timings were measured
on a container ~40% faster than the current one (Viterbi 15.07 vs 21.23
µs/symbol). An idle re-measure (load 0.28) reproduced 21.23, ruling out
contention. Rather than pick a winner, both readouts are reported side by side
as the evidence for the machine-dependence the caption already claimed, with
provenance in `results/coded_latency_compute_machines.json`. The invariant that
carries the argument: **BCJR/Viterbi = 1.944× on A, 1.941× on B**. Dropped the
claim that the soft MLP read-out is cheaper than hard — soft wins on A, hard on
B, and repeat runs on one machine flip it, so that difference is inside the
noise floor. If timings are ever re-measured, add the machine rather than
overwrite.

**Ch2 gained §2.6, channel-coding background** (convolutional codes, Viterbi,
BCJR, puncturing/spectral-efficiency/AMC) — Ch5's coded study previously used
all of it with no grounding, against the "theory lives in Ch1/Ch2" rule. Added
`BahlCockeJelinekRaviv1974BCJR` to `thesis/chapters/references.bib` (note: that
is the bib `main.tex` actually uses; the root `references.bib` is a stale
duplicate with different keys). A self-audit of that new section against
`relaynet/coding/*` caught three real errors before review — see
`techContext.md` gotcha #6.

**Gap worth knowing: `verify_thesis_tables.py` checks table cells only, so any
figure quoted in prose is unguarded.** A stale 10-trial `1.35×` survived four
commits of table updates in §5.4.2 before being caught by hand; the 100-trial
value is 1.29×, which the table and the paragraph above it already stated. When
re-running anything, grep the prose for the old values too.

**Open:** author will review the 124-page document later; PR #25 has not had a
fresh Copilot review since all of the above landed.

## SUPERSEDED (2026-08-24): merged to main; thesis at 120 pages

PR #23 (`claude/porting-md-file-l6xzsr` -> `main`) merged 2026-08-23/24 on top
of PR #15 below: block-DF reliable-decoding-regime study (new Table 5.7),
AK #33 fix, abstract reconciliation, and an Appendix E repair (chapter-
numbering drift from the 16-QAM removal below). Full writeup at the bottom of
this file, "Latest (2026-08-24)". A further branch restart after that merge
removed every BPSK-with-Rayleigh configuration from Ch.6 (unknown-channel
chapter), per author instruction -- see the same bottom entry.

PR #15 (`claude/porting-md-file-l6xzsr` -> `main`) merged 2026-08-22. **`main`
is the base and the source of truth from here**; branch off it for new work and
merge back through a pull request. Do not commit to `main` directly -- see the
workflow note below. The old feature branch is fully contained in `main` and can
be deleted.

**Conflict you will hit, and how it resolves.** The "Git Safety" section of
`.clinerules/90-safety.md` still reads "Always push to `clean-thesis` branch
only." Do not follow it for new work. That instruction is superseded by fact,
not by preference. As of this note (2026-08-22) `clean-thesis` had not moved
since 2026-07-18, contained no commit `main` lacked, and `main` was 128
commits ahead of it. Those counts drift; re-derive them with
`git rev-list --count origin/clean-thesis..origin/main` and its reverse rather
than trusting the numbers here. What does not drift is the direction: every
`chapters/**` change through the 120-page reduction is on `main` and none of it
is on `clean-thesis`, so pushing thesis edits there would fork the thesis onto
a dead branch. The rule text was deliberately left in place by the repository
owner, who confirmed `clean-thesis` is a stalled branch; it is recorded here as superseded rather
than edited there. If the owner ever revives `clean-thesis`, this note is what
needs revisiting first.

**Workflow in force (owner instruction, 2026-08-22).** Every fix goes on a
branch and returns through a pull request with a Copilot review requested; when
the review posts, its findings are verified against the source, the real ones
fixed, and the cycle repeats until the review is clean. Nothing is pushed
straight to `main`.

What landed after 2026-08-19, in order:

1. **Theoretical-bounds verification.** DF-theory and single-hop-floor overlays
   added to Fig. 10 and Table 2; ergodic Rayleigh (Shannon) capacity column
   added to Table 42. `verify_thesis_tables.py` extended to check both.
2. **Two rounds of independent review addressed.** Round 1: revision
   annotations suppressed, master experiment ledger appendix, Limitations for
   single-seed training and unequal training budgets, multiple-hypothesis
   caveat, generalization language tightened. Round 2 (five blocking items):
   stale canonical BERs in Ch.8 replaced from Table 2's 0 dB row; a figure
   captioned AWGN in a Rayleigh chapter corrected; the false "sequence- and
   bit-optimal detection coincide for BPSK" claim fixed in both places;
   **H3 downgraded to Partially supported** and the 11,201-parameter
   "overfitting" claim withdrawn (that model exists in no results file);
   **H4 renamed to an equal-parameter-budget comparison**.
3. **Copilot review.** Three findings, all real: a tail double-count in
   `coded_latency_capacity.py` (frame lengths 1-2 symbols long; no MCS
   selection flipped), `NaN` in a results JSON, a sentence fragment in Ch.2.
   A second pass added two more, fixed here.
4. **Scope reduction to 120 pages (from 151).** Removed: the 16-QAM extension
   chapter, the Mamba-S6 study (**the old H5, the SSM training-speed
   hypothesis, was dropped**), the AWGN calibration study, the
   per-architecture runtime table,
   the constraint-length sweep table (finding kept as a paragraph), and
   figures that only re-plotted an adjacent table. 16-QAM survives *only* as
   an MCS rung in the link-adaptation study, with a scope note saying so.
   Mamba-S6 survives as a data point in the canonical comparison, since
   dropping one architecture's measured result while keeping its peers would
   be selective reporting.

Standing verification gates, all green at the merge: `verify_thesis_tables.py`
389 cells / 0 inconsistencies, 159 tests, cold XeLaTeX rebuild 0 errors /
0 undefined refs / 0 bidi errors, 120 pages.

**Hypothesis numbering (renumbered 2026-08-22).** Dropping the old H5 left the
thesis posing H1-H4 plus H6, with a visible gap at 5. The unknown-channel
hypothesis has therefore been renumbered **H6 -> H5**, so the thesis now poses
a contiguous **H1-H5** and the Chapter 3 list renders 1-5. No hypothesis
statement, result or outcome changed -- only the label. Historical records
(`RERUN_CHANGELOG.md`, the `_`-prefixed dead chapter files) still use the old
numbering on purpose and must not be renumbered.

**Supervisor review, 2026-08-22 — "READY WITH MINOR REQUIRED REVISIONS".** Of the eight
items, four were applied (items 4, 5, 6 and 7), item 3 was declined, items 1
and 2 were not defects, and item 8 needs a human. Items 1 and 2
("AComparative", "SystemModel") do not exist in the source or the rendered
PDF and are artifacts of the reviewer's text extraction, most likely from the
stale Overleaf copy -- do not "fix" them.
Item 3 (script and JSON names in the ledger) was declined: those sit in Appendix C,
which is where reproducibility artifacts belong. Item 8 (faculty page limit) needs
a human against the formal regulations: 120 pages total = front matter 1-6, body
7-109, references 110-112, appendices 113-117, Hebrew abstract 118-120.

**Outstanding follow-ups.** The Hebrew abstract is machine-produced and needs a
native speaker. Supervisors last saw a six-hypothesis draft in which H5 was the
SSM training-speed hypothesis; they need telling both that it was withdrawn and
that "H5" now denotes the unknown-channel hypothesis they knew as H6. Note that the "thesis submitted" decision recorded
further down refers to an *earlier* version; whether this 120-page revision has
been submitted has not been stated, so neither assume it has nor that it has
not.

## DECISION IN FORCE: the cGAN stays out of the results

Instruction 2026-08-18: "drop the cgan for now". The cGAN-inclusive re-run was stopped mid-flight and its driver deleted. **Do not re-add the cGAN without a fresh instruction.**

Two findings from the attempt, both worth not rediscovering:

1. **The surviving cGAN numbers cannot be reused.** `relaynet/relays/cgan.py` was created 2026-04-01; the cGAN results still in the repo are dated 2026-03-23, so they come from a superseded implementation. This is the same trap as the VAE: its March numbers (0.3928 at 0 dB) differ from the current implementation's (0.3359) by far more than the SNR-convention change explains, which `results/vae_convention_ab.json` demonstrates by controlled A/B. Splicing March cGAN values into tables measured with today's code would be mixing implementations, not filling a gap.
2. **A cGAN column cannot be run separately and pasted in.** Training it consumes the shared RNG stream, so its presence shifts every other relay's numbers; a table assembled that way would have rows from two different draws. Adding the cGAN means re-running each affected study end to end and re-transcribing.

**Cost, measured not guessed:** a probe at 2,000 samples x 5 epochs took 4.1 s, extrapolating to ~1.1 h per training at the production 50,000 x 200. The real run blew past that — over 1 h 50 m on a single training with no completion — so the linear extrapolation from a small probe understates it badly. Section 7.11 would need three trainings, one per activation, and is the stage to drop first if this is ever revisited.

**State is unaffected.** The run was killed before writing any output; every result file is the one committed earlier, and the verifier is at 349 cells / 0 inconsistencies. Tables 2, 14, 15 and 24 report eight relays and say in their captions that the cGAN is excluded.

## Latest: AWGN companion comparison removed from Ch5 — QPSK/Rayleigh takes its slot
User: "move the qpsk Rayleigh to chapter 5 instead of awgn over Rayleigh". Ch5's canonical section had three tables (Rayleigh BPSK / AWGN companion / QPSK-vs-BPSK on Rayleigh); the AWGN companion is now deleted and QPSK/Rayleigh is the second table (**now Table 5.5**, renumbered from 5.6).
Removed: `tbl:table2awgn` + its 2 paragraphs, `fig:fig10awgn`. `results/awgn_comparison_ci.png` and `scripts/plot_awgn_companion.py` are now orphaned — left in the repo, not referenced.
**[SUPERSEDED 2026-08-22 — §5.2 no longer exists.]** It was removed entirely in the 151→120 page reduction, and the simulator is now calibrated on the canonical channel itself against the closed-form two-hop DF composition. Do not restore it. *At the time of this entry the position was:* §5.2 (AWGN calibration) is untouched and must stay, because the closed forms the simulator validates against are AWGN expressions. What went away is any *relay* measured on AWGN in the canonical chapter. Appendix E's AK#4 response was updated accordingly; it had cited the companion table as part of AWGN's bounded role, so leaving it would have dangled a `\ref` and misdescribed the design.
`check_table2awgn` deleted from `verify_thesis_tables.py` (source map + registry + function). **Verifier now 327 cells / 0 inconsistencies** (was 352; the 25 are the companion's). Cold build: exit 0, **146 pp**, 0 undefined refs.
**Build gotcha reconfirmed:** deleting `main.aux` before `latexmk` makes bibtex exit 12 with "I found no \citation commands". Not a real failure — just run `latexmk` again (twice, to settle refs). Cost 2 extra passes to rediscover.

## SUPERSEDED (2026-08-22): thesis tables stay frozen

**This decision is no longer in force.** It is kept for history because it
explains why `results/` and `chapters/` diverged for a period. It was overtaken
by explicit later instructions that required editing chapter tables directly:
adding the DF-theory and Shannon-capacity columns, correcting the stale Ch.8
BER figures, and the scope reduction that removed several tables outright. Every
such change was verified against its source file by `verify_thesis_tables.py`,
which reports 389 cells and 0 inconsistencies. Do not re-freeze tables on the
strength of the text below without a fresh instruction.

### Original decision (historical)
User submitted the thesis, then instructed "Keep" in answer to a choice between (a) freeze the submitted tables and land the re-run as data only, and (b) carry on re-transcribing. Reading taken: **(a)**. Consistent with `.clinerules/90-safety.md` (never alter numerical results without explicit instruction), and the cheaper error to recover from if the reading is wrong.

**So: commit re-run outputs under `results/`, do NOT re-transcribe any `chapters/*.tex` table.** The submitted PDF and the branch will therefore diverge on data — that is intended, not drift. Do not "fix" the mismatch by quietly updating tables; it needs a fresh instruction.

**When integration is eventually authorised**, the affected surface is:
- `tbl:table2` + `tbl:table2awgn` (ch05) ← `results/bpsk_comparison/{rayleigh,awgn}.json` — loses its cGAN column
- `tbl:table14ray` (ch05 Table 5.6, canonical QPSK) + `tbl:table14` (ch06) ← `results/modulation/*.json`
- `tbl:table24` (ch06) ← `results/all_relays_16class/` — loses its cGAN row; ch06 prose currently cites cGAN's 16-class failure (0.353/0.282) and must stop
- `tbl:table15` (ch06) ← `results/qam16_activation/` — lean 5-relay set
- `tbl:table8` (ch05, hypothesis H4) ← `results/normalized_3k/3k_rayleigh.json`
- §5.2's lean-set paragraph, which was written when only the AWGN companion was lean
Then: `python3 verify_thesis_tables.py`, cold `latexmk -xelatex`, `pytest tests/`.

## Why the re-run covers everything, not just the AWGN/BPSK tables
Two findings from scoping it, both worth not re-deriving:
1. **Every learned relay trains through `awgn_channel`** (`relaynet/utils/activations.py:214`). The 3 dB fix therefore moved the trained *weights*, so Rayleigh and QPSK/16-QAM results are stale too — even though `fading.py` was never touched and complex modulations never hit the corrected real-noise branch. Do not assume "channel unchanged ⇒ results valid" in this repo.
2. **`results/bpsk_comparison/rayleigh.json` (source of the canonical headline table) carried `created=2026-03-23`.** Its Aug-17 mtime was just the restore-copy made after an earlier lean run overwrote it. **Judge result freshness by the `created` field inside the JSON, never by file mtime** — a pre-fix backup copy looks fresh to `ls`.

## Re-run in flight (`scripts/rerun_all_experiments.sh`, started 16:56Z)
7 stages, sequential (4 cores, no CUDA). cGAN dropped everywhere per the lean instruction. Two tiers, deliberately not uniform: **breadth (8 relays)** for 7.2/7.3, 7.10, 7.8, 7.17 — those tables exist to compare architectures, and `tbl:table8` *is* hypothesis H4, so leaning them would delete findings rather than shrink them; **lean (AF/DF/MLP/Transformer/Mamba-2)** for the 7.11 and 7.13 activation ablations, where the variable is the activation and 7.13 is 12 combinations.
Order: 7.1 ✅(7s) → 7.2 → 7.10 → 7.17 → 7.8 → 7.11 → 7.13, chosen so an interruption still leaves the load-bearing tables refreshed. Est. 12–16 h. Logs in `results/rerun_logs/`.
`--skip-relays` had to be fixed first: it matched literal display names, but one relay appears as "MLP (169p)"/"MLP-3K"/"MLP 16-cls", so lean runs of 7.8 and 7.17 silently skipped nothing. Now family-based (`relay_family()`), mamba2 tested before mamba_s6.

## Latest: canonical restructure — Rayleigh carries BPSK **and** QPSK; AWGN is the baseline
Swapped what Ch5 and Ch6 each own. Previously Ch5's headline comparison ran on AWGN/BPSK (the one channel Appendix E comment 4 says the thesis draws no conclusions from) while QPSK-on-the-canonical-channel sat in the extension chapter — backwards. Now:
- **§5.2 "Simulation Baseline: AWGN Calibration"** — AWGN's role stated up front: it is where closed forms exist, so it is what the simulator is validated against. Its relay comparison (Table 5.5, **lean set AF/DF/MLP/Transformer/Mamba-2**, 0–8 dB) is a baseline; no relay is ranked on it. Cut at 8 dB because beyond that every relay reads zero at any feasible bit budget (20 dB AWGN needs ~6.6e24 bits).
- **§5.3 "Canonical Relay Comparison (SISO, Rayleigh, BPSK and QPSK)"** — the QPSK-vs-BPSK block moved in from Ch6, now **Table 5.6**.
- **Ch6 "Extension: Multi-Level Modulation (16-QAM)"** — keeps only the constellation needing a different relay formulation; its QPSK block replaced by a pointer to §5.3.

**Seven places asserted the canonical setup as BPSK-only** and all now read "complex baseband, BPSK and QPSK": ch01 (scope para, scope-table caption, Channel row, Modulation row, E1/E2/E4 summary rows), ch03, ch04, ch08, ch09. Appendix E's AK#4 response argues why this is still *one* setting: topology/channel/metric each stay single-valued and QPSK is the two-axis use of the same baseband through identical relays.

**Verified:** cold `latexmk -xelatex` exit 0, **149 pp, 0 undefined refs**; `verify_thesis_tables.py` **352 cells / 0 inconsistencies**; `pytest tests/` **119 passed**.

**Open follow-ups (NOT done):**
1. **Ch6's AWGN tables `tbl:table14`/`table15`/`table24` are still on the pre-correction AWGN convention** — they predate the 3 dB `sigma^2 = N0/2` fix and need a re-run (~1 h each even on the lean set). The verifier does not cover them (see its own "informational" footer).
2. **Ch7 flat-channel control passes by 0.0097 against a 0.010 tolerance** — margin too thin to trust; needs a larger trial budget or a defended tighter tolerance.
3. ~~Overleaf push~~ — **CLOSED, do not attempt. The user syncs Overleaf manually** (instruction, 2026-08-17: "Stop overleaf sync I will do it manually"). The `overleaf` remote (`git.overleaf.com/69cd8f24043dbf2a2982370`) is deliberately left configured because the user needs it; its presence is **not** an invitation to push. Do not run `git push overleaf`, do not rebuild `git subtree` splits, and do not reopen the problem — the agent proxy 403s that host anyway, Overleaf bans the force-push the divergent history would need, and the project carries 163 objects of unrelated history. Deliver work by pushing to `claude/porting-md-file-l6xzsr` on GitHub and leave the Overleaf leg to the user.

## Latest: MIMO equalization section REMOVED (completing AK comments 2/4/6)
Audited all 17 supervisor (AK) comments in `thesis/ak_comments.json` against Appendix E — all 17 documented, and the verifiable claims hold EXCEPT two gaps found:
1. **AK ch02 #7 (MMSE→LMMSE) was only partially applied** — 3 equalizer refs still said MMSE (SIC ordering/detection steps + the "outperforms linear MMSE" sentence). Fixed first, then made moot by (2).
2. **The whole "Theoretical Foundations: MIMO Equalization" section had survived a deletion Appendix E already claimed** — Appendix E's "Summary of removed material" explicitly lists "the $2\times2$ MIMO second hop and its ZF/LMMSE/SIC equalization" as removed (AK comments 2, 4, 6), but §2.6 was still in ch02. User caught this ("The mmse was removed that's why not appearing" / "The MIMO"). **Section now deleted** (36 lines: ZF/LMMSE/LMMSE-SIC equations, V-BLAST steps, 2 eq labels + section label). Nothing depended on it: 0 citations inside, 0 refs to its equation labels; the only 2 refs to its section label were in Appendix C (rewritten to point at future-work instead) and Appendix F item 11 (rewritten to record the removal). Post-removal label/ref audit: 220 labels, 181 refs, **0 broken**.
**Consequence:** "MMSE" now appears in the thesis ONLY in its correct non-linear sense (MMSE-optimal estimator E[x|y]) — so AK's LMMSE terminology comment is fully satisfied by construction. Pages: annotated 131, clean 128.

## Latest: all 24 REV findings resolved inline + Appendix F added (on main)
User reported still seeing `\REV` blocks flagging *unfixed* issues. Applied the actual fix for every outstanding recommendation, removed all REV/revblock artifacts from every compiled chapter (now **zero** repo-wide), and added **Appendix F "Independent Review Findings and Resolutions"** documenting all 24 findings in 3 groups (11 substantive / 8 consistency / 5 editorial) + a "recorded but no change needed" paragraph for the praise items.

Substantive fixes applied this round: AF end-to-end SNR now cited + variable-gain assumption stated; universal-approximation overclaim split into exact-fixed-σ² vs approximate-family; Mamba **A**=−exp(A_log) Hurwitz convention stated (the exp(ΔA)→0 step was unjustified); VAE result caveated (stochastic z at inference, deterministic-decoding variant never tested — paradigm claim softened in BOTH ch02 §2.3.3 and ch05); "identifiability" → **estimation-variance cliff** at 5 pilots (LS is overdetermined, 5 eqs/3 taps — the real mechanism is variance; CI 0.119±0.084 now quoted, pulled from the npy); "only option that remains reliable" → "only *one-shot* option" (CMA is also pilot-free, untested at L=40); wall-clock caveat; ch03 Perfect-CSI scope qualified to canonical core; ch04 eq:relay-received-siso rewritten to post-compensation |h₁|x+ñ form + h(·)→𝓗(·) to kill symbol collision; DF composition formula exact form; MIMO §2.6 reframed as background.
Editorial: misdirected (Equation~) pointers repointed; noise-convention **quote→numbered Remark** (was a bare \ref resolving to the section number) + both citing sites updated; Mamba block markup rebuilt (addcontentsline was inside the equation env); enumeration (i)(ii)(iv)(v)→(iii)(iv); ch06 stale `h1-partially-confirmed` label renamed; ch07 item 8 split into 3 items.

**Then, per user request, the annotations were RESTORED as inline `Fix applied:` records** (27 of them, one per fix site) and kept in BOTH bundles including the clean one — the user wants the record of what changed visible inline, not only in Appendix F. Then, on the follow-up instruction "Unclean", the two bundles were **re-separated**: `thesis_overleaf.zip` = annotated (27 notes, 132 pp), `thesis_overleaf_clean.zip` = stripped submission copy (0 notes, 129 pp). Appendix F is in BOTH — it is the permanent record, so the clean copy still documents every fix. Repo `thesis/` source stays annotated (master); the clean bundle is generated from it by the stripper. **Gotcha found while doing this:** one annotation (ch04 activation) had been spliced mid-paragraph, so the own-line strip regex missed it (26/27 strippable) — it was relocated to the end of its paragraph. If you add annotations, always put them on their OWN line or the clean build silently keeps them. The praise-only and already-recorded notes were NOT restored; only change-records. Both verified via cold-start `latexmk -xelatex`: exit 0, 132 pp, 0 undefined refs/cites, 0 bidi errors, no `??`, Hebrew intact, Appendix F present, 27 fix annotations rendered. Verifier still 200 cells / 0 inconsistencies.
**Gotcha:** a mid-edit `latexmk` run can exit 12 with "bibtex: I found no \citation commands" — that's a stale/partial `chapters/*.aux` race, not a real failure. Always re-check from a cold copy (`rm -f main.aux main.bbl chapters/*.aux`) before believing it.

## Latest: E6 blind/partial/composite now fully in the verification loop (on main)
Closed the last reproducibility gap. The three scripts already saved npys to /tmp — the July-14 originals (the run the thesis prose was transcribed from) were still sitting in this container's /tmp and were rescued into `e6_unknown_channel_results/` moments before a fresh rerun would have overwritten them. Verifier extended with `prose:E6blind/partial/composite` checks (12 new cells parsing the ch05 prose claims via anchored regexes) + these 3 scripts added to `--rerun`. **Now 200 cells, 0 inconsistencies.** One prose fix surfaced: the blind-MLSE "mid-SNR CI 0.164" is the 8 dB value (npy), and the MLP companion was 0.008 not 0.014 → prose now reads "mid-SNR (8 dB) ... 0.164 (versus 0.008 ... 0.011)"; verifier parses the declared dB. **Key finding: the E6 ported scripts are fully seeded — a from-scratch rerun reproduces the committed npys bit-for-bit** (verified on all three: every checked quantity identical to 4 decimals). PR #8 (clean-thesis→main) closed per user instruction; repo has zero open PRs.

## Latest: chapter-by-chapter fact/hallucination review + fixes (on main)
User asked for a full review of the thesis for wrong facts / LLM hallucinations, then approved fixing everything found. Verdict: no fabricated results — all analytics recomputed by hand check out (ISI slicer amplitudes, 0.25 floor, all parameter counts 169/170/1777/2946, trellis op counts, "126 pytest tests" exact). Fixes applied (all chapters + bib + zips + PDF, verifier still 0 flags):
- **references.bib**: `SamuelDiskinWunder2019MIMODetect` was a hallucinated entry (wrong 3rd author "Wunder", wrong title, wrong pages) → corrected to Samuel/Diskin/**Wiesel**, "Learning to detect", TSP 67(10):2554–2564. Removed duplicate entries `Nosratinia2004Cooperative` and `dao2024transformersssmsgeneralizedmodels` (same papers under 2 keys → appeared twice in printed refs); cites repointed. Bibliography now 27 unique entries (was 29 w/ dupes).
- **ch03**: "The Mamba architecture \cite{GuGoelRe2022SSM}" misattributed the S4 paper → `gu2023mamba`; "entirely unexplored" (PHY-wide) softened to relay-scoped.
- **ch02**: eq:df-ber-hops was P1+(1−P1)P2 (union, wrong by P1P2) → exact odd-flip form P1(1−P2)+(1−P1)P2 with reconciliation note; §2.6 MIMO reframed as background-only (no MIMO results exist), MMSE→LMMSE per Appendix E's own claim, implementation note moved to Appendix C.
- **table24 + fig51 (KEY DATA-PROVENANCE FIND)**: `grouped_bar_16class.png` was from an OLDER run contradicting the committed JSON (old fig: VAE 4-cls 0.4992 failed, CGAN 4-cls 0.0081 fine; JSON: VAE 4-cls 0.0087 fine, CGAN fails both 0.353/0.282). `ber_all_relays_16class.png` and `top3_16class.png` had already been regenerated (have `_orig` backups); grouped_bar was missed. Regenerated grouped_bar from committed JSON (root + thesis copies); rewrote fig51 caption; set ALL table24 cells from JSON (single provenance): 4-cls 0.00867 across relays, 16-cls MLP 0.00017/S6 0.00033/Mamba2 0.00167, VAE/Hybrid/Transformer 0 (caption notes resolution floor ~2e-4, no ratio quoted for zero cells).
- **Timing drifts**: "<3 s training" → "<5 s" (abstract, ch06 ×2; table13 says 4.9 s); "S6 1.83 s" → 1.88 s (ch06 vs table13).
- **ch07**: "a few dB behind Viterbi" → precise 1–1.5 dB (ISI) / ~2 dB (composite); 30–90× wall-clock claims now carry reference-implementation caveat (ch05 §complexity, fig caption, ch07).
- **Appendices**: stale `ch00_frontmatter.tex` filename → `frontmatter.tex`; VAE "PyTorch (CUDA)" → "(CPU/CUDA)"; Appendix C now documents the shipped-but-unused MIMO equalizers.
- Both Overleaf zips patched (full keeps REV, clean REV-stripped via validated stripper — regex: remove revblock env + lines that are solely `\REV{...}`); clean zip fresh-compile verified: 124 pp, 0 undefined refs/citations, no REV leakage. Repo PDF rebuilt (129 pp annotated).
- **Still unverifiable from committed data**: E6 blind/partial/composite prose numbers (CMA 2.4e-3 etc.) — only PNGs + scripts committed, no npy; suggested running `e6_{blind,partial,composite}_ported.py` once to close the loop. Bergel/Akdemir bib entries unverified (user to confirm).

## Latest: 6 verifier-flagged thesis table cells fixed (branch claude/cleanup-temp-scripts)
Completed the "6 Flagg cells fix" from the `verify_thesis_tables.py` verification work. `verify_thesis_tables.py` (the single publish-ready verification script; reads thesis `.tex` longtable rows and compares cell-by-cell against committed JSON/npy/closed-form sources) flagged 6 transcription errors. All fixed in `chapters/ch05_experiments.tex` (commit `ab2f250`), each corrected to its authoritative source — no numbers tuned:
- **ber_validation Rayleigh row** (4 dB, 16 dB): `9.10E-2`/`7.58E-3` → `7.71E-2`/`6.17E-3`. Matches closed-form `0.5*(1-sqrt(g/(1+g)))`, confirmed by 4M-bit MC. 10 dB was already correct.
- **table24 CGAN row**: copy-paste artifact (`0.00811 / : / :`) → committed 16-class results `0.3530 / 0.2817 / ---`.
- **tableE6flat "Unknown gain" DF + MLP-170 rows**: stale pre-bugfix values → committed post-bugfix `e6_unknown_channel_results/e6_flat_ported_results.npy` (DF `0.0681/0.0330/0.0131/0.0050`, MLP `0.0682/0.0333/0.0132/0.0050`). **Gotcha**: the verifier references `res[rkey][0]` — the *first trial row* of the (2,11) array, NOT the mean over trials. The phase and iqimb rows already matched row0, so gain was simply transcribed from stale data. Don't compute `.mean(axis=0)` when reproducing these — use row0 to match the verifier's convention.

After fix: verifier passes 185/185 cells, 0 inconsistencies, exit 0. (STOCHASTIC_TABLES tolerances: tableE6/tableE6flat 0.010, table24 0.002 — this is why only the 8/12 dB gain cells were flagged, not the within-tolerance 16/20 dB.) **Branch note**: this session's designated branch is `claude/porting-md-file-l6xzsr`, but the fix was committed to `claude/cleanup-temp-scripts` because its base (the verifier + cleaned repo, commit `75d7f9e`) lives only there — flagged to user.

## Latest: full LaTeX environment set up + × mojibake fixed on clean-thesis
Two follow-ups from the thesis-review/PDF work: (1) got a fully faithful compile working (real Hebrew RTL via `bidi.sty` from `texlive-lang-arabic`, real Times New Roman/Arial/Courier New via `ttf-mscorefonts-installer`, worked around a python3.11/3.12 `apt_pkg` mismatch blocking its dependency's postinst) — see `techContext.md` "Compiling the thesis" section for the exact recipe, this environment starts with zero LaTeX installed every session. (2) Found and fixed a real, pre-existing bug: 12 occurrences of a double-UTF-8-encoded `×` (rendering as `Ã—`) in `chapters/ch09_appendices.tex`, introduced during an old table/figure relocation pass. **This time did it correctly**: checked `clean-thesis`'s actual history first (confirmed present on its real tip, confirmed unintentional via `git log -S`), applied the fix by checking out `clean-thesis` directly (not this branch), committed and pushed there (`d626b67`), then switched back to `claude/porting-md-file-l6xzsr`. Verified via full recompile before AND after committing (zero undefined refs both times).

Noted but not fixed (touches preamble structure, not asked): `bidi` package logs "Oops! you have loaded package X after bidi package" for amsmath/amstext/amsthm/caption/xcolor/etc. — a real package-ordering issue by bidi's own self-check, but non-fatal in nonstopmode and the Hebrew page still visually renders correctly. Present in every compile of this thesis, not something this session introduced.

## Latest: thesis general-review pass — one mistake made and reverted, rest of the review still valid but unactioned
User asked for a general quality/correctness review of `chapters/*.tex`. Ran existing `audit_clinerules.py` plus independent checks (label/ref consistency, citation-key consistency, table/figure numbering, appendix ordering vs `.clinerules/40-appendices.md`). Findings: (1) 8 figures in `ch05_experiments.tex` apparently violating "no figures in Ch5", (2) table label gaps (`tbl:table18`-`23` missing, `25`+ exist beyond documented range), (3) figure label gaps (`fig:fig6`, `37`, `38` missing), (4) appendix section ordering differs from the documented spec. Also ruled out two false positives from `audit_clinerules.py` itself (equation-citation check has a regex bug; bold-text/hardcoded-ref flags were non-issues).

User approved fixing #1. **This was a mistake** — the 8 figures were deliberately added by the user on `clean-thesis` (the actual authoritative thesis branch per `.clinerules/90-safety.md`) in commit `d5912c2` ("add 1 fig/experiment in ch05"). This session's branch forked directly from `clean-thesis`'s current tip, so the `.clinerules` docs (which say "no figures in Ch5") are simply stale relative to that deliberate restructure. Caught when user said "compare this with the last commits from the Claude chat" — reverted immediately (`5248440`), confirmed byte-identical to `origin/clean-thesis` for that file afterward. Full writeup: `techContext.md` gotcha #5.

**Findings #2-4 were never acted on**; at the time this cross-check pointed at `clean-thesis`, but see the 2026-08-22 resolution above — `clean-thesis` is now confirmed stalled and `main` is the source of truth, so any remaining review of these findings should be done against `main`'s current `chapters/**`, not `clean-thesis`.

**Superseded 2026-08-25**: the structural note that used to sit here (pointing at `clean-thesis` as the authoritative branch for `chapters/**`) was corrected once `main` was confirmed to strictly contain `clean-thesis`'s full history plus a month of further work. `CLAUDE.md`'s scope-boundary section, `.clinerules/90-safety.md`, and `.clinerules/00-general.md` now all say the same thing: `main` is authoritative, branch off it, push there via PR, never push to `clean-thesis`.

## Latest: rescaled Tier-1 findings to project-standard scale (10×100k) — thesis integration EXPLICITLY DEFERRED
Asked to review all QPSK/symmetric-hop findings from this thread and propose which are thesis-ready. Assessment: three "Tier 1" results were solid/mechanism-confirmed but only run at dev scale (5×50k) — (1) symmetric-hop relay comparison, (2) MLP-QPSK-classifier vs Viterbi-Genie (BER + latency), (3) worst/medium/ideal CSI pilot-tier comparison. User said "Do so" (rescale + integrate into thesis).

**Before touching any thesis file**, investigated the actual `chapters/*.tex` structure and found a real structural blocker: **there is no existing "Chapter 7 / E6 unknown-channel/Viterbi" content anywhere in the compiled thesis.** Grepped all of `chapters/*.tex` for "Viterbi"/"ISI"/"unknown channel" — zero matches. The canonical "E6" in `chapters/ch05_experiments.tex` is a completely different, unrelated experiment (CSI Injection & LayerNorm for 16-QAM/16-PSK, part of the E1-E8 sequence) — a genuine naming collision with `PORTING.md`'s "Chapter 7 (E6)" terminology. `chapter7_experiments.md` (root-level) is a separate, differently-structured markdown doc (9 relay strategies incl. Transformer/Mamba/CGAN) that doesn't match our AF/DF/MLP/Viterbi E6-addendum work either. Appendix C (`ch09_appendices.tex`) does NOT contain the "all results come from relaynet" reproducibility claim `PORTING.md` paraphrases — it's a generic architecture description.

**Surfaced this to the user via AskUserQuestion before proceeding** (per `.clinerules` plan-review requirement for thesis-side changes). User's answer: **"Rerun, don't update yet the results"** — i.e., proceed with the rescale, do NOT touch `chapters/*.tex` or make any thesis-placement decision right now.

**Executed**: rescaled all three scripts to `N_TRIALS=10, N_BITS=100_000` (edited in place — the dev-scale 5×50k values are gone from these files now, only the rescaled numbers exist going forward) and ran all three in parallel background jobs. All qualitative findings replicated at the larger scale (DF-Hard still worst at high SNR under symmetric hops; MLP-QPSK still ~3% BER gap vs Viterbi-Genie; worst-case 5-pilot tier still has 5-40x wider CIs than medium/ideal even at 10 trials).

**Caught a methodological artifact**: running the latency benchmark (`e6_mlp_qpsk_vs_viterbi.py`) concurrently with the other two background jobs inflated the measured MLP-QPSK latency 4x (39.42ms vs the true ~9ms) due to CPU contention, dropping the "Viterbi is Nx slower" ratio from ~180x to 42.5x in that run's output. Caught by comparing against the earlier isolated 5-trial measurement, then corrected via a clean re-measurement (repeats=7, no other jobs running): **183.1x**, consistent with the original isolated figure. Patched the saved `.npy`'s `lat_mlp`/`lat_vit` values with a `latency_note` explaining the correction — **do not trust the raw in-run latency print from that background job's stdout log; use the patched .npy or the note.**

**Results persisted to the repo** (git-tracked, will NOT be lost on session restart, unlike everything in `/tmp` so far this session): `e6_qpsk_rescaled_results/` — 3 PNGs, 3 .npy files, and a README summarizing headline numbers and status. This is explicitly NOT inside `results/` (the thesis's canonical figures directory) since it is NOT yet thesis-integrated.

**Not rescaled / still not thesis-ready**: the QPSK tap-count (L=3/4/5) non-monotonic anomaly — mechanism still unconfirmed, explicitly flagged in the review as not ready regardless of scale.

## Immediate next step
None pending — awaiting user direction on thesis placement (was deferred, not declined). When revisited: decide between (a) a new appendix section, (b) something else the user specifies. Do NOT default to editing `chapters/ch05_experiments.tex`'s existing "E6" section — that's the wrong, unrelated experiment.

## Latest result: QPSK Viterbi three-tier CSI comparison — worst/medium/ideal (e6_viterbi_qpsk_partial_csi.py — EXECUTED)
User asked to compare partial CSI knowledge, not just ideal-vs-realistic-1% — explicitly wanted a worst case and a medium case too, and to revert to the "previous Monte Carlo setup" (N_TRIALS=5, the project's standard iteration scale used throughout most of this session, rather than the N=20 used for the genie-mechanism confirmation run).

Built `e6_viterbi_qpsk_partial_csi.py`: three CSI tiers for `ViterbiMLSEQPSKRelay`, all L=3 taps, symmetric ISI+Rayleigh+AWGN hops —
- **Worst**: 5-pilot LS estimate (just above the L=3 identifiability floor: 3 unknowns, 5 equations)
- **Medium**: 20-pilot LS estimate (realistic partial CSI, 0.08% overhead)
- **Ideal**: `Viterbi-Genie-EhScaled` (perfect fading-aware CSI, from the previous round's resolved-mechanism work)

**Finding**: Worst-5pilots is not just worse on average, it's **dramatically unstable** — CIs 10-30x wider than Medium/Ideal (e.g. ±0.040 vs ±0.001 @20dB, ±0.10 at SNR=6dB), visibly non-monotonic in SNR (occasional catastrophically-bad LS fits from having almost no redundancy to average out pilot noise at only 5 pilots for 3 unknowns). This is a direct, concrete demonstration of the "Viterbi collapses at 5 pilots (LS identifiability limit)" behavior the original standalone `E6_PARTIAL` spec predicted (still in `progress.md` → Not started) — now shown for real in the ported QPSK framework. Medium-20pilots is already close to Ideal and stable (most of the estimation penalty gone with just 4x more pilots than worst case).

Chart: `/tmp/e6_viterbi_qpsk_partial_csi.png`, data: `/tmp/e6_viterbi_qpsk_partial_csi_results.npy` (ephemeral).

## Latest result: 1%-pilot-overhead Viterbi-Est vs Viterbi-Genie, QPSK — RESOLVED, was genie mis-specification not a bug (e6_viterbi_qpsk_pilot_overhead.py — EXECUTED, 2 rounds)
User asked to compare ISI decoding "with 1% pilot overhead" — extends the genie-CSI assumption used everywhere else in this repo's Viterbi work to a realistic LS channel estimate from a pilot preamble (250 pilots per 25,000-symbol QPSK data payload, transmitted through the SAME `channel_h1` instance immediately before the data, re-estimated fresh every trial/SNR via `ViterbiMLSEQPSKRelay(pilot_symbols=(y_pilot, pilot_symbols), channel_len=L)`). L=3 taps, symmetric ISI+Rayleigh+AWGN hops.

**Round 1 (5 trials)** found Viterbi-Est-1pct consistently, slightly beating Viterbi-Genie (same sign at all 11 SNR points) — flagged as an unconfirmed hypothesis at the time.

**User pushed back correctly**: "it should not be better than genie" — asked for more Monte Carlo trials. Instead of just re-running with more trials, ran a direct diagnostic first: repeated the LS pilot fit 200x in isolation and compared the estimated taps to the true taps. **Confirmed mechanism precisely**: LS-estimated taps average to `true_taps * E[|h|]` (E[|h|]=√π/2≈0.8862, matches to <0.2%), NOT the raw unit-energy taps `Viterbi-Genie` uses. Root cause: `ComplexISIRayleighChannel` applies Rayleigh fading as a per-symbol multiplicative gain AFTER the ISI convolution, but per this repo's established convention "Viterbi-Genie" only ever knows the static ISI shape, never the fading — its branch metric implicitly assumes unit gain, a genuine model mismatch against a channel whose average output magnitude is scaled by ~0.886. The LS fit can't separate fading from ISI shape, so it accidentally lands on a better-calibrated metric.

Added `Viterbi-Genie-EhScaled` (genie taps × analytic E[|h|]) to test this directly, and reran at **N_TRIALS=20** (4x the original) for statistical confidence. **Confirmed**: Genie-EhScaled and Viterbi-Est-1pct are now statistically indistinguishable at every SNR point (e.g. @20dB: 0.2273 vs 0.2272, well within combined CI), and both consistently beat the original mis-scaled Genie by ~0.002–0.005 BER (stable, tight CIs ±0.0004–0.0012, confirmed real not noise). **Conclusion: the user's intuition was correct — nothing beats a truly-correct genie CSI. The original "Genie" simply wasn't the true upper bound because its assumed model didn't match the actual channel physics (fading-blind vs a channel that has fading).** This is now a resolved, well-understood, documented finding — not an open hypothesis.

Practical takeaway: 1% pilot overhead gets you performance statistically equal to a *properly-specified* genie — channel estimation is essentially free at this budget for a 3-tap channel. Both correctly-calibrated Viterbi variants stay well ahead of MLP-QPSK (~0.227-0.229 vs ~0.237 @20dB) and dramatically ahead of classical relays (~0.34–0.38).

**Lesson for future genie/oracle baselines**: when a channel model has multiple independent impairments (e.g. ISI + fading), always double check that "genie" CSI covers ALL of them consistently with what any given relay's branch metric actually assumes — a partial-CSI genie can be a weaker baseline than an estimator that (even accidentally) picks up the missing piece. When a non-genie method beats a genie baseline, investigate the genie's assumptions directly (e.g. via a targeted diagnostic isolating the suspected mechanism) before concluding it's just Monte Carlo noise or asking for more trials as the first move — more trials confirms an effect is real, but doesn't explain it.

Chart: `/tmp/e6_viterbi_qpsk_pilot_overhead.png`, data: `/tmp/e6_viterbi_qpsk_pilot_overhead_results.npy` (ephemeral).

## Latest result: 4-class MLP classifier for QPSK vs Viterbi-Genie, incl. latency (e6_mlp_qpsk_vs_viterbi.py — EXECUTED)
User asked (garbled dictation, clarified via AskUserQuestion) for: a proper MLP-QPSK relay using **4-class classification** (not the BPSK-only regression `MLPRelay`), compared against Viterbi-Genie and classical relays, scoped to **L=3 taps only for now**, plus a latency comparison MLP vs Viterbi.

Built `MLPQPSKClassifierRelay` (`relaynet/relays/mlp.py`, exported via `relaynet/relays/__init__.py`) — window=11 (I/Q concatenated, input_size=22), hidden=7, softmax output over the 4 Gray-coded QPSK constellation points, trained with cross-entropy/Adam. Class-index-to-symbol mapping is identical to `ViterbiMLSEQPSKRelay.ALPHABET` so outputs are directly comparable. 193 params total. Verified forward pass / output magnitudes (constant modulus = 1.0, correct for QPSK) before training.

Full-scale run (5×50k, L=3, symmetric ISI+Rayleigh+AWGN hops, same methodology as the tap-sweep): **MLP-QPSK tracks Viterbi-Genie closely across the whole SNR range** (e.g. @20dB: MLP-QPSK 0.2363 vs Viterbi-Genie 0.2289 — ~3% relative gap), both far below AF/DF-Hard/DF-Soft (~0.34–0.38). **Latency: MLP-QPSK is ~179x faster than Viterbi-Genie** (9.5ms vs 1700ms for a 50k-symbol block, 0.19 vs 34 μs/symbol) while sacrificing only a small amount of BER — the concrete "MLP wins on wall-clock despite Viterbi being asymptotically optimal" result that E6_COMPLEXITY (still not-started in `progress.md`) was meant to establish, now demonstrated for real on QPSK.

Chart: `/tmp/e6_mlp_qpsk_vs_viterbi.png` (BER panel + latency bar chart), data: `/tmp/e6_mlp_qpsk_vs_viterbi_results.npy` (ephemeral). L=4/5 not rerun with the MLP classifier yet — explicitly deferred ("for now only l=3").

## Latest result: Viterbi-Genie MLSE for QPSK (e6_viterbi_qpsk.py — EXECUTED)
User asked "How is soft decision inferior to hard?" (answered from `e6_sim_enhanced_multimod.py` data: DF-Hard wins at low/moderate SNR via denoising-on-correct-decode, loses at higher SNR / on denser constellations because ISI-driven errors are systematic and hard-decision commits to them at full confidence with zero recoverability — QAM16 showed this most starkly, DF-Hard inferior across nearly the whole 0-16dB range). Follow-up "what's the optimal DF decoder for QAM16" → answered conceptually: neither hard nor soft memoryless decision is optimal against a *memory* (ISI) impairment; the real optimum is sequence detection (Viterbi/MLSE) or a learned sequence estimator. User then asked to implement **Viterbi only for QPSK** (explicitly not QAM16, scope note).

Built `ViterbiMLSEQPSKRelay` (`relaynet/relays/viterbi.py`) — generalizes the existing BPSK `ViterbiMLSERelay` trellis to the 4-symbol Gray-coded QPSK alphabet (16 states for L=3 taps), complex branch metrics. Verified noiseless ISI round-trip gives exactly 0 BER before running the full sweep. Exported via `relaynet/relays/__init__.py`.

Ran `e6_viterbi_qpsk.py` (new script, full scale 5×50k, unknown ISI → AWGN, reuses `DFHardRelay`/`DFSoftRelay` from `e6_sim_enhanced_multimod.py`): **Viterbi-Genie breaks completely away from the AF/DF-Hard/DF-Soft ISI floor (~0.18–0.23) starting ~6dB, crosses BER<1e-2 at 10dB, reaches ~0 by 14dB** — while all three classical relays stay pinned at the floor regardless of SNR, confirming the "memory needs sequence detection" argument concretely for QPSK. Output: `/tmp/e6_viterbi_qpsk_comparison.png`, `/tmp/e6_viterbi_qpsk_results.npy` (ephemeral).

## Latest result: MLP-170 vs Viterbi-Genie BPSK vs Viterbi-Genie QPSK — CAUGHT A CONFOUND (e6_mlp_vs_viterbi_qpsk.py)
User asked to compare MLP-170 to Viterbi-QPSK. The naive comparison (MLP-170's numbers from `e6_sim_enhanced.py`, Viterbi-QPSK's from `e6_viterbi_qpsk.py`) looked like QPSK-Viterbi crushed BPSK-MLP dramatically — but that was **not a fair comparison**: `e6_sim_enhanced.py` used `RayleighChannel` for hop 2 (fading + AWGN, caps high-SNR BER around ~0.005 regardless of relay), while `e6_viterbi_qpsk.py` used plain `ComplexAWGNChannel` (no fading floor). Caught this before presenting it as a real finding — re-ran all three relays under an *identical* scenario (unknown 3-tap ISI → plain AWGN, no fading) in the new `e6_mlp_vs_viterbi_qpsk.py`.

**Corrected result**: Viterbi-Genie (BPSK) and Viterbi-Genie (QPSK) are statistically indistinguishable at every SNR (e.g. 0.0046 vs 0.0043 @10dB, both ~0 by 14dB) — exactly as theory predicts (for coherent Gray-coded detection with real ISI taps applied to a complex QPSK stream, I/Q decouple into two independent BPSK-equivalent problems with identical per-bit SNR, so BER-vs-SNR_dB is provably modulation-invariant here). This also cross-validates `ViterbiMLSEQPSKRelay` against the pre-existing, previously-verified `ViterbiMLSERelay` — the near-perfect match is a correctness check, not just a physics curiosity.

MLP-170 (BPSK) trails Viterbi-Genie by roughly 1.5–2dB in the transition region (e.g. reaches BER<1e-2 around 11–12dB vs Viterbi's ~9–10dB) but both converge to ~0 by 16dB — consistent with the original E6_VITERBI finding (~1.5dB Viterbi advantage @1e-2 BER), now confirmed under the QPSK-comparable scenario too.

**Lesson for future comparisons**: always check hop-2 (and hop-1) channel objects match exactly across scripts before comparing BER numbers pulled from different files — even same-scenario-sounding runs can silently differ. Chart: `/tmp/e6_mlp_vs_viterbi_qpsk_comparison.png`, data: `/tmp/e6_mlp_vs_viterbi_qpsk_results.npy` (ephemeral).

## Latest result: symmetric-hop relay comparison (e6_relay_comparison_symmetric.py — EXECUTED)
User pointed out every prior E6 relay comparison in this repo made hop 2 easier than hop 1 (clean AWGN or Rayleigh-only, no ISI) — a relay that fixes hop 1 got a free ride on hop 2, conflating relay quality with channel asymmetry. Asked to redo it with **symmetric hops: same channel model (ISI + Rayleigh + AWGN) on both hops, agnostic to transmitter/receiver**, to isolate relay-architecture effects only.

Added `ISIRayleighChannel` (real) and `ComplexISIRayleighChannel` (complex) to `relaynet/channels/e6_channels.py` — combined unknown 3-tap ISI + coherently-compensated Rayleigh magnitude fading + AWGN, same taps/SNR convention as the rest of the framework. Used identically (same taps, independent per-hop RNG/fading realizations) for hop 1 AND hop 2 in the new `e6_relay_comparison_symmetric.py`. Important modeling note baked into the script's docstring: "Viterbi-Genie" here still only knows the static ISI taps (matching every other E6 Viterbi comparison in this repo) — the Rayleigh fading is NOT part of its genie CSI, deliberately, to see how an ISI-only-aware relay degrades once fading is layered on top. Also: the destination does plain hard-decision demod with no hop-2 equalization, so even a theoretically perfect relay still gets re-corrupted by hop 2's own unequalized ISI+fading — there's an unavoidable shared floor by construction.

Full-scale run (5×50k, BPSK: AF/DF-Hard/DF-Soft/MLP-170/Viterbi-Genie; QPSK: AF/DF-Hard/DF-Soft/Viterbi-Genie), key findings:
- **DF-Hard becomes the *worst* relay at high SNR** (0.384 @20dB, worse than AF's 0.337 and DF-Soft's 0.337) — hard-decision lock-in from hop 1 now compounds with hop 2's own independent ISI corruption, making it actively counterproductive rather than just non-monotonic.
- **AF and DF-Soft plateau hard** around 0.34 BER, barely moving from 0dB to 20dB — the double impairment saturates them almost immediately.
- **MLP-170 and Viterbi-Genie both bottom out around 0.225–0.230 BER by 14–20dB** — clearly the best (≈1.5× lower BER than classical relays) but nowhere near zero, exactly as expected: neither can touch hop 2's uncorrected impairment, only hop 1's.
- **BPSK and QPSK numbers are statistically indistinguishable per relay again** (e.g. Viterbi-Genie 0.2253 BPSK vs 0.2263 QPSK @14dB) — same modulation-invariance property as the earlier fair comparison, further cross-validating `ViterbiMLSEQPSKRelay`.

Chart: `/tmp/e6_relay_comparison_symmetric.png` (2-panel BPSK/QPSK), data: `/tmp/e6_relay_comparison_symmetric_results.npy` (ephemeral).

## Latest result: QPSK BER vs ISI tap count, L=3/4/5 (e6_viterbi_qpsk_tap_sweep.py — EXECUTED)
User asked to extend the symmetric-hop experiment along a new axis: more ISI taps, QPSK, under the Rayleigh channel (i.e. `ComplexISIRayleighChannel` built in the prior round). Benchmarked trellis cost first: `ViterbiMLSEQPSKRelay` decode time scales ~4x per extra tap (L=3: 1.8s, L=4: 6.1s, L=5: 23.6s per 50k-symbol block; L=6 ~98s, not attempted). Capped the sweep at L∈{3,4,5}, dropped trials from 5→3 to keep runtime ~tractable (~20min total), taps = geometric decay `h_k = 0.7^k`, symmetric hops (same profile both hops, independent realizations), relays AF/DF-Hard/DF-Soft/Viterbi-Genie (QPSK).

**Key finding — non-monotonic in L, not a straightforward "more memory = worse":**
- AF/DF-Soft degrade monotonically with L (0.336→0.374, 0.337→0.375 @20dB) — expected, since fixed-unit-energy taps spread thinner across more taps shrinks the direct-tap fraction for any non-equalizing receiver.
- **DF-Hard and Viterbi-Genie both hit their *best* BER at L=4, not L=3**: Viterbi-Genie floor @20dB goes 0.230 (L=3) → 0.172 (L=4) → 0.199 (L=5); DF-Hard goes 0.381 → 0.292 → 0.330. Confirmed real (CIs ±0.001–0.002, not noise).
- **Working hypothesis, NOT confirmed**: two competing effects as L grows — genie-CSI Viterbi gets more ISI structure to exploit on hop 1 (pulls BER down) vs. hop 2 (never equalized by anything, plain hard-decision demod at destination) getting harder as its direct-tap energy fraction shrinks (pulls BER up). L=4 might be a sweet spot where the first effect still wins; by L=5 the second effect claws back. Told the user explicitly this is a hypothesis, not an established mechanism — flagged per the repo's scientific-integrity convention (report discrepancies plainly, don't assert unconfirmed mechanisms as fact).
- Did NOT push to L=6+ (would need ~20+ min just for that one tap length at this trial count) — offered as a next step if the user wants to see whether the trend keeps oscillating or the L=5 uptick reverses again.

Chart: `/tmp/e6_viterbi_qpsk_tap_sweep.png` (4 panels: L=3/4/5 individually + Viterbi-Genie-only overlay across L), data: `/tmp/e6_viterbi_qpsk_tap_sweep_results.npy` (ephemeral).

## Still explicitly scoped out (per user instruction / not yet requested)
- **QAM16 Viterbi** — user said "no, viterbi only for qpsk". Do not build a 16-QAM trellis (256 states for L=3) unless asked.
- **AI relays (MLP) for QPSK/16-QAM** — `MLPRelay` regresses a single real tanh output per window, valid for BPSK only; would need a multi-output/complex-output redesign. Not started.

## Latest: all 4 remaining PORTING.md experiments ported (E6_COMPOSITE, E6_BLIND, E6_PARTIAL, E6_COMPLEXITY)
Completed the full PORTING.md scope this session (all 7 of 7 experiments now have a `relaynet` port; see `progress.md` for full numeric details per script):
- **E6_COMPOSITE** and **E6_BLIND**: verified full-scale against PORTING.md targets (composite: AF/DF-diff floor ~0.254, MLP-169 0.0051 @20dB; blind: CMA/MLP ~0.0024/0.0026 @20dB, Viterbi-blind instability reproduced).
- **E6_PARTIAL** (`e6_partial_ported.py`): panel (a) pilot sweep collapses at 5 pilots to **0.1192**, matching PORTING.md's stated "0.119" almost exactly; panel (b) block-length sweep shows overhead 25%→1% (L=40→1000) as specified. Panel (b)'s source script was never in the repo (only cached `.npy` survived) — reconstructed from spec + that file's structure, then verified full-scale.
- **E6_COMPLEXITY** (`e6_complexity_ported.py`): panel (a) analytical flop counts confirm the honest caveat (Viterbi cheaper per-flop at BPSK/L=3: 64 vs 330); panel (b) wall-clock uses relaynet's **actual** `ViterbiMLSERelay`/`MLPRelay` (not hand-rolled reimplementations, unlike the standalone script) — measured 30.8x–85.1x speedup, within the standalone's stated 30–90x range.

All 4 committed and pushed to `claude/porting-md-file-l6xzsr` (commits `7888b8c`, `b708208`, `3aeeba3`, `8266edd`).

## Latest: E6_SIM/VITERBI/FLAT rescaled to 10×100k, real bugs found and fixed in E6_FLAT, thesis-integration blocker found
User said "Yes" to continuing into the previously-identified gaps. Rescaled all three to project-standard 10×100k and ran them alongside the actual (unmodified) `experiments-standalone/e6_sim.py`/`e6_viterbi.py`/`e6_flat.py` at their native 5×50k budget for a literal comparison (not just against PORTING.md's stated targets).

- **E6_SIM, E6_VITERBI**: matched the standalone tightly at every SNR point, no issues.
- **E6_FLAT**: the rescale surfaced two REAL bugs in `e6_flat_ported.py`, previously mischaracterized in `progress.md` as "spec may be too strict for finite trials":
  1. F1's DBPSK path thresholded `diff_detect()`'s recovered symbol with `>= 0` instead of `< 0` (inverted vs. the convention used everywhere else in the file) — a pure sign-flip bug. Signature: BER climbed toward 1.0 as SNR increased instead of falling toward 0. **Lesson**: BER worse than ~0.5 that gets worse with SNR is never sampling noise — it's a sign/inversion bug, investigate immediately rather than blaming Monte Carlo variance.
  2. The 3 flat-channel classes (`FlatPhaseChannel`/`FlatGainChannel`/`BranchAsymmetryChannel`) hold persistent, advancing internal RNG state; the experiment runner called the channel separately per relay (AF/DF/MLP) within a trial, so the three relays were being compared against three *different* random unknown-channel draws instead of the same one — breaking the entire point of these "control" experiments (showing DF ties MLP absent memory/ISI) and inflating the MLP-vs-DF gap far past the ≤0.0036 target. Fixed by drawing bits + hop1 once per trial, shared across all three relay branches (hop2 likewise paired via a separate shared-per-trial RNG).
  3. Also fixed a training-diversity shortfall: `train_mlp()` drew only 1 random θ/gain/asymmetry realization per SNR during training vs. the standalone's 4 — fixed to match.

  Post-fix full-scale results: F1 gap 0.0075, F2 0.0041, F3 0.0050 (target ≤0.0036) — now the same order of magnitude as the standalone's own F1 gap (0.0037, itself right at the target), so this is the genuine MC/training-seed floor at this trial budget, not a further bug. Committed as 3 separate fixes (`433e9f7` sign+pairing, `c794cf1` training diversity).

- **Thesis-integration blocker found**: checked `chapters/ch05_experiments.tex` (the thesis's real experiments chapter) directly — it has its own 8 experiments (E1–E8), and its own "E6" (`E6: Input Normalisation and CSI Injection`, SISO 16-QAM/16-PSK + CSI/LayerNorm ablation) is a **totally different experiment** from anything in `experiments-standalone/`'s E6-prefixed scripts (blind/unknown two-hop ISI channel, Viterbi vs MLP). There is no "Chapter 7" in this thesis at all (`ch07_equation_ref.tex` is an equation appendix). The "E6" name is a coincidental internal numbering scheme in `experiments-standalone/`, not a thesis chapter reference. This means PORTING.md's "After porting — update the thesis" checklist (replace `results/e6_*.png`, update Ch7 tables/Appendix C) has no literal target — there's nothing existing to replace, and the real thesis "E6" section must NOT be confused with or overwritten by this work. Flagged to user, not resolved — where (or whether) to add this content to the thesis is the user's call, not something to guess at, especially given `chapters/**`'s separate `clean-thesis` governance.

## Latest: PORTING.md work merged to main; thesis-integration blocker resolved (appendix-only)
The 15-commit PORTING.md branch was merged into `main` via PR #4 (user said "So merge" after asking to check for a "merge issue" — there wasn't one, the work just hadn't been merged yet; clarified this and merged).

Then generated all 13 thesis-styled figures (E6_SIM x4, E6_VITERBI x2, E6_FLAT x3, plus newly-generated E6_COMPOSITE/BLIND/PARTIAL/COMPLEXITY x4) and asked the user where this belongs in the thesis via `AskUserQuestion` (retried successfully after an earlier attempt hit a tool AbortError — same failure mode as before, just worked this time). User picked **appendix-only, no Ch5 change** over a new E9 or a new standalone chapter.

Implemented as Appendix A.14 on `clean-thesis` (commit `64c4dc9`) — see `progress.md`'s "Thesis-integration blocker — RESOLVED" section for full details: 7 subsections (one per experiment) with compact tables + figures, a single-sentence Ch6 Future Work pointer, distinct `unkchan_*` naming to avoid the real thesis's own unrelated "E6" section, full recompile verified via `check_log.py` (zero undefined refs) and visual page inspection via PyMuPDF. This is likely the last major open item from the original PORTING.md task — the full 7-experiment port is now: ported, verified, rescaled where flagged, bug-fixed, and integrated into the thesis as supplementary material.

## Immediate next step
None pending — awaiting user direction. Nothing blocking. Possible future asks: update Appendix C's reproducibility statement to mention this supplementary work by name (currently the appendix section documents itself but Appendix C doesn't cross-reference it), or extend E1-E8's own rescale/verification work if the user wants the same rigor applied there.

## Environment issue (unresolved, non-blocking for local work)
Git push to `origin/claude/porting-md-file-l6xzsr` has been failing intermittently this session (`fatal: could not read Username for 'https://github.com'`), and commit signing has also been failing (stop-hook flags commits as Unverified). This is an environment credential/signing service issue, not a repo problem — retried with backoff each time, work stays committed locally regardless. Check before assuming a commit made it to `origin`.

## Repo hygiene
`memory-bank/`, root `context.md`, and `CLAUDE.md` were set up earlier this session per user request — see `context.md` for the quick-start pointer. `.clinerules/` remains authoritative for anything touching the thesis LaTeX/citations/appendices.

## Latest (2026-08-15): branch reconciliation, real LaTeX toolchain installed, QPSK results written into Ch7
Note: the sections above describe an earlier arc of this branch (`ch09_appendices.tex`, Appendix A.14 supplementary section). That file no longer exists — the thesis was restructured (Overleaf import + fixes: `ch01`–`ch09` split into separate files, Appendix E/F, MIMO removed) on `main` in a separate, later work stream, then merged into `claude/porting-md-file-l6xzsr` this session (merge commit `1eac20b`; the branch's own 2 unique commits — a UTF-8 `×` fix and an old supplementary appendix — were confirmed superseded, not lost, by the restructure and Chapter 7 respectively). `claude/porting-md-file-l6xzsr` is now the current, authoritative branch; `main` is not being developed further per user instruction ("don't merge main, continue with port-md").

- **Installed a full XeLaTeX toolchain** in this container (previously absent): `texlive-xetex`, `texlive-latex-extra`, `texlive-lang-arabic` (provides `bidi.sty`, needed by `polyglossia` for the Hebrew abstract), `texlive-publishers` (provides `IEEEtran.bst`), `latexmk`. `make thesis` now works end-to-end here. Confirmed clean compile: `latexmk` exit 0, 0 undefined references/citations, 137-page PDF. This is a stronger check than prior sessions could do (no LaTeX was ever available before).
- **QPSK unknown-channel results written into the thesis** (previously computed and committed but flagged in `CHANGELOG.md` as "not yet written in"). Added `sec:qpsk-unknown-channel` (Table 7.3, Figure 7.3) to `chapters/ch07_unknown_and_mismatch_channels.tex`, right after the main BPSK unknown-ISI result. Key finding, reported plainly rather than smoothed over: the memoryless-relay failure mode (AF/DF plateau) generalizes to QPSK, but the BPSK ordering does not — MLP-QPSK (193p) ends up *below* genie-CSI Viterbi MLSE from ~2 dB upward (0.0508 vs 0.0618 at 20 dB, AWGN hop2), the reverse of BPSK where Viterbi wins by 1-1.5 dB. Traced this to a real, verified property of Viterbi MLSE (sequence-optimal, not bit-optimal — a Gray-coded QPSK trellis branch carries 2 bits, so a wrong branch can cost 1 or 2 bits, breaking the BPSK-case coincidence of sequence-ML and bit-ML) and explicitly flagged the explanation as an unverified hypothesis, not proven (no single/double-bit error decomposition was run). Also confirmed via code reading (`relaynet/channels/e6_channels.py`, `awgn.py`) that the QPSK study's SNR convention (`sigma = 10**(-snr_db/20)`) is identical to the documented `γ = 10^(SNR_dB/10)` project convention, but explicitly did **not** claim the QPSK AF/DF numbers should numerically match the BPSK table (they don't — likely from joint I+Q power normalization in the relay/AGC code path, not investigated further; flagged as an open question rather than asserted either way).
- Extended `verify_thesis_tables.py` with `check_tableE6qpsk` (32 cells, `tbl:tableE6qpsk`, source `e6_unknown_channel_results/e6_qpsk_unknown_channel_results.npy`). Full suite now 230 cells, 0 inconsistencies (was 198). `REPRODUCE.md` cell count updated to match.
- Copied `e6_unknown_channel_results/unkchan_qpsk.png` → `thesis/results/unkchan_qpsk.png` (figures must live under `thesis/results/` per `\graphicspath`).
- Committed `thesis/main.pdf` rebuild separately (commit `7aad93c`) before the QPSK content change, confirming the Overleaf-imported bidi/package-ordering fix holds under a real toolchain, not just prior manual reasoning.

## Latest (2026-08-15, cont'd): Monte Carlo scale audit across Ch7
User asked to "make sure all runs ran with mc = 10 and with ci 95". Audited every `e6_*_ported.py`/`e6_qpsk_unknown_channel.py` script plus `run_experiments.py` (Ch5/6) for `N_TRIALS` and CI formula:
- **Confirmed MC=10, 95% CI (1.96·σ/√n)**: `e6_sim_ported.py`, `e6_viterbi_ported.py`, `e6_flat_ported.py` (all rescaled 2026-07-14, commit `4928e65`), `e6_qpsk_unknown_channel.py`, and `run_experiments.py`'s default (`--num-trials 10`; `--quick` drops to 3 but that's smoke-test only, not used for thesis-integration runs). `relaynet/simulation/statistics.py`'s `compute_confidence_interval` also defaults to `confidence=0.95`.
- **Found a stale-text bug**: `ch07_unknown_and_mismatch_channels.tex`'s "Trials" bullet and two table captions (tbl:tableE6, tbl:tableE6flat) still said "5 trials × 50,000 bits" — a leftover from *before* the July rescale that the 2026-08-15 Overleaf import never picked up (the Overleaf draft predates the rescale by a month but was imported after it). The numeric table cells were already correct/verified against the rescaled data; only the stated methodology text was wrong. Fixed in 3 places, re-verified (still 230/0), recompiled clean.
- **Found a genuine (not textual) gap**: composite (§7.1.3), blind (§7.1.4), and partial-posterior (§7.1.5) sub-studies really do run at 5, 5, 6 trials × 40,000 bits — `e6_composite_ported.py`/`e6_blind_ported.py`/`e6_partial_ported.py` all carry a `# standalone's own dev budget` scale, never rescaled like sim/viterbi/flat were. Asked the user how to handle it (rerun+rewrite prose+new plotting code vs. rerun-data-only vs. disclose-only); **user chose disclose-only**. Added explicit trial-count/bit-budget statements to all 3 subsections' setup paragraphs and all 4 associated figure captions (composite, blind, 2x partial-posterior sweep). No data changed, no numbers in the prose changed — only truthful disclosure of the actual (smaller, already-CI95%-correct) Monte Carlo budget used for these three.
- `thesis/main.pdf` rebuilt and committed after each round of ch07 edits (QPSK section, then this audit); still 0 undefined refs, 137 pages throughout.

## Latest (2026-08-15, cont'd): closed 3 outstanding AK follow-up comments
User: "Now you have all the data available apply the requested changes from AK." Audited every `\AK{` in the live (uncommented) document for ones with no subsequent `\GZ`/reply — found 3, all second-round pushbacks nested inside an earlier `\REV`:
1. Abstract (`frontmatter.tex`): "AF outperforms DF at low SNR" — checked against `tbl:table2` (canonical Rayleigh) and its AWGN counterpart; DF beats AF at every SNR point 0-20dB on both channels, no crossover in the tested range. Resolved with the actual data rather than argument.
2. Abstract: "You cannot refer to a model you've never mentioned" (re: MLSE) — rewrote the abstract sentence to name the ISI impairment inline instead of relying on a forward reference to Ch7.
3. `ch01_introduction.tex` window-realizability remark: "either drop this or define the competing model" — kept scoped as architecture-only, pointed to Ch7's (now QPSK-inclusive) competing-model definition rather than duplicating it.
All 3 closed inline with `\GZ{}` replies matching the document's existing annotation style (verified via page-render, they show as footnotes). `ak_response_appendix.tex` (Appendix E) itself was already fully paired (17 AK / 17 GZ) and untouched. Recompiled clean: 0 undefined refs, 138 pages (was 137).

## Immediate next step
None pending — awaiting user direction.

## Latest (2026-08-15, cont'd): AWGN companion comparison added to Section 5.3
User asked about the BPSK+AWGN trials and to list all experiments. Found: AWGN appears twice in the pipeline — (1) channel-model validation (E1, 20x50k, theory-vs-sim calibration, already in the thesis) and (2) a full 9-relay comparison (`results/bpsk_comparison/awgn.json`, MC=10x10k, generated but never used in any table — Ch1 explicitly said "AWGN appears only as the analytical calibration limit"). User then said "5.3 add instead of bpsk Rayleigh" — added AWGN as a companion table+figure in Section 5.3, alongside (not replacing) the Rayleigh one:
- New `tbl:table2awgn` (Table 5.5) + `fig:fig10awgn` (Figure 5.5), same 9-relay/6-SNR format as `tbl:table2`/`fig:fig10`, sourced from the already-existing `awgn.json` and the already-existing (already-committed) `results/awgn_comparison_ci.png` figure — no new simulation needed.
- Updated Ch1's now-inaccurate "AWGN retained as analytical calibration [only]" claims (scope table + System Model paragraph) since it's no longer calibration-only.
- Added `check_table2awgn` to `verify_thesis_tables.py` (54 cells). Suite now 284 cells, 0 inconsistencies (was 230). `REPRODUCE.md` cell count updated.
- Recompiled clean: 0 undefined refs, 139 pages (was 138). Visually confirmed both table and figure render correctly and cross-reference each other.

## Immediate next step
None pending — awaiting user direction.

## Latest (2026-08-15, cont'd): Ch7 sub-studies rerun at full scale; CMA divergence bug found and fixed
User gave broad latitude ("I don't mind rerun new experiments or restructuring... as long as the professor is pleased"), so the previously disclose-only gap (composite/blind/partial at 5-6x40k) was actually closed. Two REAL defects surfaced — both fixed rather than written up as findings:

1. **CMA divergence (genuine bug).** `cma_dfe` used a fixed unnormalized step; the CMA error is cubic in |o|, so it's a positive-feedback loop. Proved directly: max|w| = 1.50 over 40k samples, `inf` over 100k. The first 10x100k rerun gave CMA 0.128 @20dB vs the old 0.0024 — which, taken at face value, would have been published as "CMA degrades". It was an overflow artifact. Fixed with NLMS normalization (`mu/(eps+<seg,seg>)`) in BOTH `e6_blind_ported.py` and `e6_partial_ported.py`; verified stable at 10k/20k/40k/100k. This is a *stronger* classical baseline, so the comparison got harder for the MLP, not easier. Disclosed in the thesis text as a correction.
2. **Trials = channel draws.** `RandomISICompositeChannel` redraws ISI/PA/phase per `__call__` = per trial. So for blind/partial, bits-per-trial only sharpens ONE channel's estimate; only trial count averages the family. Nominal "10x100k" would have been scientifically worse than what it replaced. Chose **50x20k** (1M bits, 50 draws = 10x the old ensemble) for blind+partial; **10x100k** for composite (fixed taps, so bits do help). All studies now M>=10 → the Wilcoxon M=5 caveat in Ch4 is gone.

Result changes (all updated + verified): pilot crossover moved from ~10 to ~20 pilots (Viterbi 0.0545 vs MLP 0.0487 at 10 pilots — it now LOSES there); 5-pilot collapse persists (0.1235±0.0304); composite MLP@8dB 0.130→0.126; the "MLP-large slightly worse at high SNR / mild overfitting" claim WITHDRAWN (now identical 0.0050, diffs both directions within CI — H3 still holds via a cleaner argument); blind CIs requoted at 8dB.
**Open point CLOSED with data**: "whether CMA fails to converge at L=40 was not measured" → now measured: 0.1723 @L=40, 0.1653 @L=1000, vs 0.0645 with a 20k block. CMA does not converge within ≤1000-symbol blocks. Panel (b) is now a much sharper argument: Viterbi and MLP identical (~0.049) at every L, but Viterbi pays up to 25% overhead and the other pilot-free option (CMA) fails outright.
Added `scripts/plot_e6_studies.py` — regenerates all 4 Ch7 figures from the npys, closing the "no regeneration path" gap flagged earlier (previously only cached .npy survived).
Verifier: 284 → **304 cells, 0 inconsistencies**; prose coverage nearly tripled (blind 5→9, partial 4→13, composite 3→10) at 5x tighter tolerance (0.002-0.004 vs 0.010-0.030). Gotcha hit and fixed: rewriting the prose broke the old regex-based checkers, and a bad splice deleted `check_table26`/`check_ber_validation` — restored from git. **Always re-run the verifier after rewriting prose; the checks are regex-pinned to exact wording and silently drop to 0 cells otherwise.**
Recompiled clean: 0 undefined refs, 142 pages (was 139).

## Immediate next step
Overleaf push still pending — `git.overleaf.com` is blocked by this environment's egress policy, and the user's local GitHub Desktop attempt hit `git subtree` ancestry errors (the Overleaf project has 163 objects of unrelated history) plus an Overleaf server-side force-push ban. Unresolved.

## Latest (2026-08-19): Coded block-DF added — new experiment, not a re-run
User asked to actually measure the caveat Remark `rem:df-terminology` had only asserted ("the reported DF results should not be read as bounds on coded block-DF performance"), then to sweep constraint length "low to max K=7" across both QPSK and 16-QAM, then to write it into the thesis (abstract EN+HE, intro/system model, other chapters where applicable).

**New code** (`relaynet/coding/`): `ConvolutionalEncoder`/`ViterbiCodeDecoder`, rate-1/2, generalized from a hardcoded K=3 to K∈{3,5,7} via standard maximal-free-distance generators. The Viterbi decode step was rewritten from a nested-Python-loop ACS to a fully vectorized one (every trellis state has exactly 2 predecessors sharing one input bit — a direct consequence of the generic shift-register update) — ~15-20x faster, needed to make K=7's 64-state trellis practical; verified numerically identical to the unvectorized version first. 16-QAM needed a genuinely separate decoder (`convolutional_qam16.py`, `QAM16CodeDecoder`): its 2-bit Gray mapping onto one PAM-4 level is not decomposable into independent per-bit soft observations the way QPSK's is, so this has its own joint-level branch metric, kept as a separate class rather than risk destabilizing the QPSK decoder while a background job depended on it. `CodedDecodeAndForwardRelay`/`...QAM16` implement genuine block DF (decode full frame, re-encode, re-modulate, forward) via the standard `.process()` relay interface.

**Learned relays**: reused existing architectures on the new coded task rather than building new ones — `MLPQPSKClassifierRelay` (unchanged, retrained on coded windows, window widened to 21) and the Mamba-S6 module from `checkpoints/checkpoint_20_mamba_s6_relay.py` (raw `MambaRelay`, not `MambaRelayWrapper` — its `.train()`/`.process()` are hardcoded to per-axis real classification or the 16-QAM-only 2-D classifier, neither of which is a QPSK joint 4-class classifier over coded windows, so training/inference went directly against the underlying module).

**Findings** (results/coded_df_experiment.json): (1) coded block-DF beats uncoded symbol-wise DF above ~8 dB but is *worse* below ~4-6 dB — the classic conv-code error-propagation threshold, sharper for stronger K; a K-sweep found larger K does NOT monotonically help within this frame length (200 info bits)/trial budget (K=3 stayed competitive with or ahead of K=5/K=7 almost everywhere). (2) Neither coded-aware learned relay beats the classical Viterbi decoder even with real temporal structure to exploit (unlike the canonical memoryless channel's "no temporal structure" finding) — same H2/H3 pattern, Mamba-S6 (24k params) showing no clear edge over the 756-param MLP.

**Mistake made and caught**: the completed Mamba-S6-coded run's results were merged to disk but not committed before a later `git checkout` (reverting an unrelated smoke-test corruption) silently reverted the file to its pre-Mamba state. Caught by checking `git log` against the actual JSON keys before proceeding; restored from the completed run's own logged output (not recomputed/altered) and committed immediately. **Lesson: commit real experiment output the moment it's confirmed good, before doing any further `git checkout` on the same file for an unrelated reason** — checkout reverts to the last commit, not to "whatever's safe to discard."

**Thesis integration**: new §5.x + subsection in `ch05_experiments.tex` (`tbl:table34`-`36`), forward-pointers from Ch1's remark and system-model paragraph, Ch8's limitations/future-work items rewritten from prospective to retrospective, English abstract extended, Hebrew abstract found stale (still on the pre-four-layer-ladder framing from earlier this session) and rewritten paragraph-for-paragraph to match — flagged to the user as machine-produced Hebrew needing native/domain review. Also fixed a second leftover BPSK-canonical error found along the way (Ch8 limitations list: "core experiments use BPSK" → QPSK is canonical). `verify_thesis_tables.py` extended with `check_table34/35/36`; caught one real rounding transcription error (0.157745 written as 0.1578, fixed to 0.1577) before it shipped.

**Verification**: cold `xelatex→bibtex→xelatex→xelatex` exit 0, 150 pages (was 146 at session start), 0 undefined refs, 0 bidi errors, Hebrew pages visually inspected as rendered images. `verify_thesis_tables.py`: 421 cells, 0 inconsistencies (was 349). `pytest tests/`: 138 passing (was 119; +19 in `tests/test_coding.py`).

## Immediate next step
Overleaf bundles (`thesis_overleaf.zip`/`thesis_overleaf_clean.zip`) not yet rebuilt after this pass — do that next if the user wants updated zips. Otherwise none pending — awaiting user direction.

## Latest (2026-08-24): PR #23 merged, then all BPSK+Rayleigh removed from Ch.6

**PR #23** (already merged before this entry): the block-DF study extended into
the reliable-decoding regime (new `coded_reliable_regime.py` + Table 5.7),
fixing an overclaim (block-DF's "ideally capacity-achieving code" premise was
never actually reached by the coded-study measurements it was cited against).
AK #33 (system model stated twice) fixed via a Ch.1 trim. Both abstracts
reconciled to match `ch09_summary.tex`'s established wording, which
incidentally brought the page count back to 120 from a temporary 121.
Appendix E (excluded from the build, audit-log only) repaired: the 16-QAM
chapter removal below had silently shifted every chapter after it up by one,
so five "Ch.~7" references there were actually Ch.~6 — replaced with
`\ref{sec:unknown-channels}` so it can't drift again.

**Follow-up (this branch, post-merge restart)**: author noticed BPSK-with-
Rayleigh configurations still present in Ch.6 and asked for all of them
removed. Three distinct occurrences existed, all removed:
1. Table `tbl:tableE6`'s "Unknown ISI -> Rayleigh" row/curve (BPSK study).
2. Table `tbl:tableE6`'s "Control: canonical Rayleigh" row/curve (BPSK, no
   ISI -- the H2 sanity check for this chapter).
3. Table `tbl:tableE6qpsk`'s "QPSK: ISI -> Rayleigh" row/curve (the QPSK
   repeat of the same study).

Only the AWGN variant of each survives. Consequences traced and fixed:
- Ch.6's own setup bullets and H5 conclusion paragraph (the "two boundaries"
  framing was literally built around the removed control being the "second
  boundary" -- retitled "with one boundary" rather than leaving a dangling
  reference).
- Ch.4's configurations table caption and two prose sentences that said
  "Hop-2 is AWGN or canonical Rayleigh".
- Ch.8's H5 outcome-table row (dropped "indistinguishable from it under the
  Rayleigh second hop" and "on the canonical control it only matches DF
  (H2)").
- `appendices.tex`'s master experiment ledger, rows for `tbl:E6`/`tbl:E6qpsk`
  (left the other ledger rows alone -- flat/composite/partial/blind never
  actually used Rayleigh despite also saying "AWGN / Rayleigh" there; that
  looks like a pre-existing copy-paste inaccuracy, out of scope for this ask).

**No plotting script existed** for `results/e6_unknown_channel.png` (the
figure predates any committed regeneration path -- unlike
`scripts/plot_e6_studies.py`'s four figures, this one's only survivor was the
PNG itself). Wrote `scripts/plot_e6_unknown_channel_awgn.py` and
`scripts/plot_e6_qpsk_unknown_channel_awgn.py`, both re-plotting the single
surviving AWGN panel from the *already-committed* `.npy` data (no
re-simulation), writing to both `results/` and `thesis/results/` per the
existing dual-location convention. Verified the re-plotted curves match the
table numbers exactly before wiring them into the tex.

`verify_thesis_tables.py`'s `check_tableE6`/`check_tableE6qpsk` needed zero
code changes -- both are already table-row-driven (they only process setup
labels actually present in the tex), so deleting rows just means fewer cells
get checked. Confirmed: 409 -> 361 cells, 0 inconsistencies.

Verification: `latexmk` clean (0 errors/undefined refs, still 120 pages),
`verify_thesis_tables.py` 361/0, `pytest` 159 passed, both regenerated
figures and all touched pages rendered to image and read back.

Committed and pushed as PR #24, then carried through several Copilot-review
rounds on the same branch: a real scope regression (an earlier fix in this
same round had wrongly generalized "Hop-2 is AWGN" to the whole chapter,
when only the unknown-ISI comparison actually changed -- flat/composite/
blind studies still use genuine Rayleigh), a wrong "170 params" figure
label, six ledger paths missing their result-directory prefix, a Hebrew
typo, BPSK/DBPSK imprecision, an ambiguous bare "Mamba" (now "Mamba-S6"),
an ambiguous ISI-filter-timing caption clause, and -- most substantively --
the two new plotting scripts initially dropped the Viterbi MLSE baseline
curves (genie CSI, 200-pilot LS) that the thesis table and figure caption
both reference; both scripts now plot all five curves the table reports.
Also caught and fixed a self-inflicted repeat of the exact Ch.7-vs-Ch.6
chapter-numbering mistake this PR's own predecessor (PR #23) had fixed in
Appendix E -- this time in this PR's own new memory-bank notes and script
docstrings.

## 2026-08-27 (cont.) -- Ch2 compression reverted; VAE claims fixed

The Chapter 2 background compression (commit 541cca4) was reverted at the
user's request: all seven removed equations are restored (Sec 2.3's ELBO
decomposition and the two-equation reparameterization trick; Sec 2.4's
multi-head attention, its parameter count, the attention matrix and the
sinusoidal positional encoding). Page count returns to 128. Sections 2.1,
2.2 and 2.6 were never touched.

Retained from that commit -- and this is the substantive part -- the fix to
a claim the thesis's own data contradicts. A thesis-wide audit for the
retracted "VAE underperforms" reading found *two* live instances, not one:

1. Sec 2.3.1 (ch02:157) attributed "the consistent VAE under-performance
   observed in this thesis" to inference-time sampling variance. Sec 2.3.3
   explicitly retracts that reading: the VAE reaches 0.00972 at 20 dB
   against DF's 0.00972 and the MLP's 0.00992 (Table 5.2). Now states the
   variance concern as a plausible handicap and defers to Sec 2.3.3 for
   what it was and was not found to cost.
2. Chapter 5 (ch05:125) still called the VAE "a consistent underperformer in
   this configuration" for the equal-3K-parameter study. Table 8 shows the
   opposite: VAE-3K runs 0.3424 / 0.2291 / 0.1267 / 0.0604 / 0.0251 / 0.0101
   across 0-20 dB -- inside the feedforward group at every SNR, and ahead of
   all three sequence models (0.4001-0.4068 at 0 dB) from 0 through 16 dB.
   Chapter 8 (ch08:245) had already been corrected and said so in as many
   words ("The earlier reading, that the VAE was a consistent underperformer,
   does not survive re-measurement"), so Chapter 5 was contradicting both its
   own table and the discussion chapter. Now states what Table 8 shows.

Already-correct instances left alone: ch05:100, ch05:155 (figure caption),
ch02:167 (Sec 2.3.3), ch08:245. The stale `\REV{}` note at ch05:126, which
described the superseded "softened to an inference-time caveat" wording, was
updated to describe the current text.

Lesson for future correction rounds: when a result is re-measured and a
claim retracted, grep the *whole* thesis for the retracted reading. The
earlier correction round fixed Chapters 2.3.3, 5 (Table 2 discussion) and 8
but missed the Table 8 conclusion paragraph, leaving a direct
chapter-to-chapter contradiction in the compiled document.

Verification: `latexmk -xelatex` clean, 128 pages, 0 undefined references,
0 undefined citations. `thesis/main.pdf` rebuilt in the same commit.

---

## Session: joint latency/memory measurement and the two-objective restructure

**Branch:** `claude/restructure-main-goal` (PR #52). PRs #50 and #51 merged during
this session.

### What was measured
`joint_latency_memory.py` puts every relay inside one identical coded chain
(rate-1/2 K=3, QPSK, 200 info bits/frame, destination-side soft Viterbi) so the
comparison is between relays alone, and labels each with its structural decision
delay. `unified_latency_axis.py` costs the same relays in MACs per symbol.
`joint_memory_precision.py` re-runs the memory sweep at 1.5M info bits per point
with Wilson intervals.

### Results that changed the thesis
- Bounded-traceback MLSE saturates at **D=3** on the 3-tap channel. Latency does
  not separate the detectors: that is fewer symbols than a window-11 relay's
  five, so a budget tight enough to exclude MLSE excludes the learned relay first.
- Block DF's frame buffering buys **no** accuracy on a memory channel.
- The crossover is arithmetic and closed-form: MLSE costs `2M^L` MACs/symbol
  against the relay's `2WH+4H`, equal at **L* = 3.35 taps**. Below it the learned
  relay is worse on cost, delay and accuracy at once -- which means the 3-tap
  channel used throughout Ch6 cannot support a cost argument against MLSE, and
  the chapter now says so.
- The accuracy ratio is **flat in L at 4.7-7.7**, not growing.

### Two mistakes worth carrying forward
1. **Page count was misread for most of the session.** `pdfinfo` counts front
   matter; the guidelines number only the body in Arabic (offset 14 here). I
   quoted 137/140/143 against a 120 limit when the real figure was ~6 over.
   *Always* derive the printed count, never `pdfinfo`.
2. **A published ratio rested on one bit error.** Part B ran at 90k info bits,
   putting the L=7 MLSE cell at a single error; "a factor of 23" was quoted from
   it and reached Ch8 and the PR body. Caught by code review, not by the
   verifier, because neither new table carried CIs. Any BER cell below ~1e-4
   needs its error *count* checked before a ratio is built on it.

### Verifier
`verify_thesis_tables.py` gained `check_joint_latency` and `check_joint_memory`
(51 cells). Wiring them up exposed three defects in the verifier itself: thousands
separators (`2{,}048`) truncated at the first group; scientific notation
(`3.20\times10^{-5}`) read as its mantissa; and my own first version keyed labels
on the pre-`clean_cell` form, silently checking 3 of 10 rows while reporting OK.
All fixed; the notation fix also cleared a pre-existing flag.

### E6 regeneration with the corrected rare-event estimator (closed)
`run_ber_first_error` no longer stops at the first error: it fixes the budget at
`10 x N1` bits and reports accumulated errors / total exposure, falling back to the
rule-of-three `3/N` upper bound when no error occurs inside the cap. All four E6
setups were regenerated on three seeds (`a3a07ab`, log in
`results/e6_sim_rerun_progress.txt`), and
`tbl:tableE6`'s S1 rows, caption, footnotes, the Layer-2 ladder row, the chapter
opener and the "Note on simulation validity" tiers were all repointed to that run.

The old estimator was materially wrong at 16--20 dB, not merely imprecise:
DF at 16 dB read `0.500` from one error in two bits, against `0.2296` from 22,959
errors over the same channel. MLP at 16 dB is now `4.79e-8` (16 errors in
334,002,040 bits); 18 and 20 dB saw no error in 10G bits and are reported as the
`3/N = 3.0e-10` bound rather than as zero.

`memory-bank/table_provenance.md` was regenerated -- `tbl:tableE6` moved from
**STALE** to **ok**, and no table in the ledger is STALE any more.

### The QPSK Viterbi benchmark was not genie CSI (round-2 review, resolved)

Chapter 7 reported a reversal it could not explain: on the QPSK unknown-ISI
channel a 193-parameter MLP matched or beat "genie-CSI Viterbi MLSE" from 2 dB
upward, where BPSK's Viterbi led by 1--1.5 dB. It offered a sequence-ML versus
bit-MAP criterion mismatch as a conjecture and named two measurements as future
work. Both now point the other way, and the cause is much simpler.

`qpsk_error_decomposition.py` ran the first of the two (single- versus
double-bit symbol errors) and **ruled the conjecture out**: the MLP beats
Viterbi on *symbol* error rate too, from about 8 dB up (0.094 against 0.113 at
20 dB), and both detectors lose almost identical bits per symbol error (1.073
against 1.090), so the Gray map is not the mechanism either. A criterion
mismatch cannot explain a detector that is behind on the criterion it is
supposed to optimize.

The real cause: the QPSK study's hop 1 is `ComplexISIRayleighChannel`, which is
`y[n] = g[n] (h * x)[n] + v[n]` with an independent Rayleigh magnitude on every
symbol. `ViterbiMLSEQPSKRelay(channel_taps=H_ISI)` models `y[n] = (h*x)[n] +
v[n]`. **It is given the taps but not the fading, so it is not genie CSI on
that channel** -- its branch residual `A^2 (g[n]-1)^2` does not shrink with SNR,
which is why its error rate flattens. Controls, same trellis:

  taps-only on the faded channel   SER 0.184 at 20 dB
  taps-only, fading removed        SER 0.000 at 20 dB
  fading-aware (true genie CSI)    SER 0.022 at 20 dB

`FadingAwareViterbiQPSKRelay` scales each branch's expected observation by
`g[n]`; `ComplexISIRayleighChannel` (and its real sibling) now record
`last_gains` so a genie detector can be handed them. With the correct benchmark
the reversal disappears: genie CSI leads the MLP at every SNR measured.

The BPSK study is unaffected -- it uses `ISIChannel`, which has no fading, so
its Viterbi genuinely is genie CSI. That difference between the two channels,
not the modulation order, is the whole of the "reversal".

The trellis itself was audited and is correct: it never returns a path less
likely than the true transmitted sequence, and with no ISI it agrees with the
nearest-symbol slicer on every symbol (asserted in
`qpsk_error_decomposition._selftest`). Two unrelated defects surfaced: both
Viterbi classes crash for L=1 (`M**0 = 1` state, and the successor is not in
the state list), and the simulator's zero pre-history at a block start is not
representable in the trellis (at most L-1 symbols per block).

Resolved at project scale. `e6_qpsk_unknown_channel.py` now runs both detectors.
Every AF/DF/MLP/taps-only cell reproduces the published table (the taps-only row
*is* the row that was published as "genie CSI"); the new genie-CSI column leads
the MLP at every SNR, 0.3300 against 0.3389 at 0 dB widening to 0.0001 against
0.0508 at 20 dB. Chapter 7's QPSK subsection is rewritten: the reversal was an
artefact of the comparator, the BPSK ordering does generalize, and the stronger
reading the old text drew -- that the learned relay was the best option among
either family -- is withdrawn. H5 itself is unaffected.

`mlp_min_size_all_channels.py`'s `isi_rayleigh` uses the same taps-only relay;
its comparator is renamed "MLSE (taps only)" and the over-reaching comment
corrected. `tbl:table-minsize` is *not* affected -- `report_minsize_vs_169
.analyse` scores every row against the MLP-169 sweep entry, not this baseline.
Only the JSON's unused `min_params_both_criteria` field is optimistic there.

### Hierarchical CIs, measured
The three-seed E6 re-run with `--reuse-rare-event` completed all four setups and
persists raw per-column BERs, so an interval can be recomputed without running
anything again. The pooled interval understates the MLP by **7-8x** (S1 8 dB:
+-1.3e-3 hierarchical against +-1.8e-4 pooled) and leaves AF and DF roughly
alone -- exactly as it should, since only the MLP has a trained network varying
across seeds. With 3 seeds the t-interval is itself noisy and occasionally comes
out *narrower* than pooled on a relay with no training variance; that is not a
counterexample, it is what 2 degrees of freedom looks like.

One consequence to remember: skipping the 16-20 dB rare-event cells changes the
RNG stream for everything after them, so the re-run is an independent
measurement rather than a bit-exact reproduction. The 8 and 12 dB means moved by
~2e-4 and the thesis now carries the new run's values throughout. Trial noise is
history-dependent because a trial's seed is not derived from (setup, seed, snr,
trial); per-trial deterministic seeding would fix that and is worth doing before
the next regeneration.

### State
**125 countable pages** against the faculty's 120 limit -- five over. Build
clean, 0 undefined references or citations. Verifier: 479 cells, 2 flags, both
pre-existing seventh-decimal roundings in `tbl:table44`. Provenance audit clean.
Tests: 179 passed.

### Theory audit of the thesis text (2026-09-01)

A pass over every theoretical claim against standard references. **The theory is
sound**: the AWGN/AF/DF/Rayleigh/QPSK closed forms all check out (Proakis, Tse &
Viswanath, Laneman 2004), the AF section correctly separates Laneman's
variable-gain formula from the implemented fixed-gain variant, the DF remark
correctly distinguishes symbol-wise slicing from Cover--El Gamal block DF, the
`w=0` sufficient-statistic argument is right, half-duplex costs cancel because
there is no direct link, and the MLSE state/branch counts and the `L*=3.35`
crossover arithmetic verify exactly.

Six findings fixed:
- The MAC convention was **promised but never stated** -- ch07 said the crossover
  held "for the operation-count convention stated above" and no such convention
  appeared anywhere in the thesis; the derivation lived only in a docstring. Now
  stated in the text.
- The MMSE non-monotonicity was left "unexplained". It is a **metric artefact**:
  MMSE is non-increasing in tap count by nesting (verified numerically), and the
  1e-1 and 1e-2 penalties are monotone; only the 1e-3 target misbehaves, and
  `worst_db_penalty` reports the max, so that one target sets the whole row. Its
  crossing sits on a 4 dB grid where interpolation is coarse.
- `2Q(sqrt(10))(1-Q(sqrt(10)))` is 0.00156, quoted as "~0.002".
- Multi-SNR training called "related to minimax"; it minimises **Bayes** risk over
  the sampled SNRs, not worst-case.
- "A single-symbol estimator is a sufficient statistic" -- the **observation** is.
- Universal approximation cited only to a textbook; Cybenko 1989 and Hornik 1991
  added.
- The thesis uses **three** observation models under the same symbol; ch04 named
  two, now names all three.

`results/mmse_equalizer_detail.json` is new: per-target penalties and attained
MMSE, so the twelve numbers the monotonicity argument quotes have a committed
source and a verifier check (`check_mmse_monotonicity_prose`).

**The 169/170 label, now fixed.** Checking *why* the counts differed turned up
a worse problem than the miscount. There are **three** relay architectures, not
one, and two land on 169 by coincidence:

| where | shape | params |
|---|---|---|
| canonical, Ch. 4 (`run_experiments.py`) | 5 -> 24 -> 1 | **169** |
| unknown-ISI + flat-memory, Ch. 6 (`e6_sim_ported.py`, `e6_flat_ported.py` non-phase) | 11 -> 13 -> 1 | **170** |
| composite / blind / pilot, and flat-phase (complex I/Q) | 22 -> 7 -> 1 | **169** |
| composite large | 22 -> 48 -> 1 | 1,153 |

`rem:window-causality` in Ch. 3 justified keeping `w>0` on the memoryless
canonical channel by claiming "the identical architecture carries over
unchanged" to the ISI chapter. **It does not**: the window goes 5 -> 11 and the
hidden layer 24 -> 13. That claim was itself a `\REV` correction written in
response to the advisor, replacing an earlier "correlated fading" justification,
so it is text they have already engaged with. A second `\REV` note in Ch. 6 had
asserted the unknown-channel relay was "$11 \to 13 \to 1$, 169 parameters" --
arithmetically wrong -- and declared the difference immaterial.

Both are rewritten to state what actually carries over (the input *format* and
the relay class, not the dimensions), and every label now matches its network:
170 for the unknown-ISI and flat-memory relays, 169 where the count genuinely is
169. Figure legends regenerated too (`plot_e6_unknown_channel_awgn.py`,
`plot_e6_figures.py`, `plot_e6_seed_comparison.py`). A stale `<5e-5` in Ch. 8's
H5 row was caught in the same pass and corrected to `4.79e-8`.

`verify_thesis_tables.check_relay_param_counts` now recomputes `i*h + h + h + 1`
for all four architectures, so a stated count and a stated shape can never
disagree again.

### How to count the pages (do not quote `pdfinfo`)
`pdfinfo` reports **142**, and that is not the number the limit is measured
against -- quoting it is a mistake this project has now made twice. The build is:

| pages | what | counts? |
|---|---|---|
| 1-2 | title page, then the inner title page with the supervision statement | no |
| 3-14 | Abstract, Acknowledgments, Contents, Symbols, Figures, Tables (folios i-xii) | no |
| **15-139** | **Chapter 1 through the Appendices (folios 1-125)** | **yes** |
| 140-142 | Hebrew title page and abstract, own numbering | no |

So countable = `pdfinfo` total minus 14 Roman front-matter pages minus 3 Hebrew
back-matter pages. The offset is verifiable two ways: folio 1 sits on PDF p15,
and `main.toc` puts Chapter 9 (Appendices) at folio 119 on PDF p133. The limit
includes the appendices.

> **The table above is the 142-page build and is now stale.** Re-measured on
> `61a6200` (2026-09-06): `pdfinfo` reports **150**, front matter is still PDF
> pp1-14, the body runs pp15-147 (folio 133 on p147), and the Hebrew back
> matter is pp148-150. **Countable = 150 - 14 - 3 = 133, i.e. 13 pages over the
> 120 limit**, not the 5 the stale figure implies. Re-derive both offsets on
> every measurement rather than reusing 14 and 3 as constants.
>
> The growth since the 142-page build is accounted for: the BCJR benchmark
> section and its table in Ch. 7, the Appendix F rewrite, the BCJRNet paragraph
> in Ch. 2, and the seed-spread material. The em-dash and draft-history passes
> trimmed less than those added.

**Margins are already at the faculty minimum** and are not a lever. `main.tex`
sets `top=2.5cm, bottom=2cm, left=3cm, right=2cm`, which is TAU Faculty of
Engineering *Guidelines* A.3 exactly -- 3 cm binding side, 2 cm on the other
three, measured from the built PDF in commit `8610554`. Cutting further would
breach the format rule rather than exploit it, so the five pages have to come
out of content.

## Stage 4.5 Mode 2 (fabricated / unverifiable citations) — CLEAR

Every entry in `thesis/chapters/references.bib` has been checked against a
publisher or preprint record by `.github/workflows/verify-citations.yml`, which
runs `scripts/verify_citations.py` on a CI runner. The development container
cannot do this: arxiv.org, api.crossref.org, wikipedia and
api.semanticscholar.org are all refused by its egress proxy, so a source can be
searched for here but never checked against its own record.

Final state across the three corpora — **0 MISMATCH, 0 FAIL in all of them**:

| corpus | VERIFIED | EQUIVALENT | ATTESTED | ACCEPTED |
|---|---|---|---|---|
| `bibliography-verified.json` (64) | 52 | 2 | 9 | 1 |
| `pr68-candidates-verified.json` (11) | 11 | 0 | 0 | 0 |
| `bcjr-candidates-verified.json` (7) | 7 | 0 | 0 | 0 |

Nothing in the bibliography is fabricated or misattributed. What the verdicts
mean, weakest last:

- **VERIFIED** — an arXiv id or DOI resolved, or a Crossref title search found a
  record with this exact title. A title search confirms the work exists; it does
  not confirm the entry's year, venue, volume or pages.
- **EQUIVALENT** — the record's title matches once a trailing parenthetical
  annotation or a spelled-out part label is removed. Two entries: IEEE files the
  BCJR paper as "… symbol error rate (Corresp.)", and Hanly & Tse's "---part II:"
  as ". II.". Kept out of VERIFIED so that every entry needing the weaker
  comparison stays visible.
- **ATTESTED** — no machine-resolvable record; the author supplied a link. Nine
  entries: six monographs plus Nosratinia 2004, Akdemir 2024 and Gündüz 2019.
  `LuckySalzWeldon1968` carries an `_attestation_note`: the supplied link is
  Garfield's *Citation Classics* commentary, not the book's own record.
- **ACCEPTED** — no record and no link; the author accepted the entry as correct.
  One entry, Higgins et al.'s β-VAE (ICLR 2017, OpenReview-only). Deliberately
  **not** pinned to arXiv:1804.03599, "Understanding disentangling in β-VAE",
  which is a different paper.

### Two things this exposed, both fixed
1. **Four entries were failing on the comparator, not the reference.**
   `normalise()` collapsed whitespace *before* stripping punctuation, so an em
   dash left a doubled space and a title failed to match itself. Punctuation now
   becomes a space and whitespace collapses after.
2. **Verdict rows were written with `bibkey: null`**, so a FAIL in the JSON could
   not be traced back to the entry it came from.

A failed title search now also records the nearest hit's DOI, so an entry can be
pinned without redoing the search by hand.

**Do not fold ACCEPTED or ATTESTED into a "verified" headline count.** The whole
value of the run is that "a human confirmed this against a record" and "a human
says this is right" stay distinguishable. `tests/test_verify_citations.py` (27
tests) holds the line, including the negative cases: Part I must never match
Part II, "(Corresp.)" must not excuse *symbol* → *bit*, a longer title that
contains the reported one is not a match, and neither an attestation nor an
acceptance may short-circuit a lookup that could have resolved.

## Page-count reduction: 133 -> 130, stopped there by explicit decision

Five commits on `claude/page-reduction` (`9f7e1c9`, `022f2d2`, `368e46e`,
`ec4498f`, `5117fbf`) recovered 3 of the 13 pages the thesis was over the
120-page limit, entirely through prose-level edits verified to change no
number, table, figure, or conclusion:

- Cut six passages that stated the same finding twice across chapters --
  once where it belongs (a results section) and again in Discussion or
  Summary, in two cases explicitly flagged "not repeated here" and then
  repeated anyway a few lines later.
- Tightened throat-clearing and restatement in Chapter 2's literature
  review, Chapter 1's opening, Chapter 8's Limitations/Future Work items,
  and Appendix F's six claim-verification subsections (~25% shorter, no
  citation or number dropped).

**Stopped at 130, nine pages still over, by the user's explicit choice.**
Every chapter (1-9, appendices) was surveyed. What remains falls into four
categories, none of which are safe to cut by continuing the same kind of
edit:

1. **Chapter 6/7 (Unknown Channels)**, the thesis's central chapter --
   every sentence carries argumentative weight (the four-layer ladder, the
   precise "family-agnostic" scoping), already through multiple correctness
   passes.
2. **Chapter 4 Methods and the AWGN/Rayleigh derivations in Chapter 2** --
   equations later referenced for validation; cutting risks the
   theory-validates-simulation chain.
3. **Appendix F** -- already tightened; further cuts mean dropping entire
   claim-verification subsections rather than compressing them.
4. **H1-H5 in Chapter 3** -- the formal hypotheses every later chapter is
   adjudicated against; deliberately left untouched even where a nearby
   paragraph (the Gap-1 citation summary) was safely trimmed.

Offered the user four options for closing the remaining 9 pages: cut the
cGAN theory subsection (~0.2-0.3pp, low risk), cut one coded-study
subsection (a real finding, 1-2pp), drop 2-3 of Appendix F's six
verification subsections (~0.3-0.5pp each), or stop and report the overage
plainly. **The user chose to stop.** The 9-page overage against the
120-page limit is therefore an open, acknowledged item, not a solved one --
closing it requires either a content-scope decision this session did not
make, or resolving the constraint a different way (e.g. checking whether
TAU's guidelines allow any of this thesis's appendix material as
supplementary rather than counted pages, which has not been verified).

25 of the 46 PNGs under `thesis/results/` are not referenced by any
`\includegraphics` in a live chapter file (checked via a script scan, not
just the earlier "47 orphaned figures" note) -- irrelevant to the page
count (they cost nothing unreferenced) but still an open decision from
earlier in this project: keep as archival, or delete.

## Page reduction, continued: still 130, cut-a-finding declined again

One more commit (`29873ab`) after the "stopped by user choice" entry above:
removed ch02's cGAN theory subsection (its one load-bearing fact was already
stated one subsection later; its citations moved to ch04 where the
architecture is actually specified) and a second duplicated equation
(ch08's Bias-Variance Analysis had its own numbered copy of ch02's
bias-variance decomposition; now cross-references it). No page moved yet.

At this point every remaining lever for sentence-level compression was
confirmed exhausted: a grep sweep for the "reported as measured", "it is
important to note" family of throwaway meta-commentary across ch04, ch05
and ch07 turned up only the one instance already cut. The user was given
concrete, word-counted candidates for what a further cut would actually
require -- three ch05 coded-study subsections (Adaptive Modulation and
Coding, Capacity Under a Latency Constraint, Throughput and Latency; each
~900-1100 words plus tables/figures, roughly 2-3 printed pages, each
carrying a real finding the Summary chapter or Chapter 8's discussion
depends on) -- and **chose to stop at 130 rather than cut a finding without
more thought**, for the second time this session.

**Status: 129 countable pages, 9 over the 120-page limit, open.** This is
not a soft target anyone is close to hitting through prose editing alone --
closing it requires either removing a genuine result (one of the three
subsections above, or an equivalent elsewhere) or resolving the constraint
a different way (the TAU supplementary-material question, still
unverified). Whoever picks this up next should not re-attempt sentence-level
tightening as the primary lever; it has been tried twice, thoroughly, across
every chapter, for a combined yield of 3.5 pages.

## 2026-09-09 -- page count re-derived; branch-lineage facts corrected

Page count re-derived from the built `thesis/main.pdf` rather than carried
forward: `pdfinfo` reports 146 total, the Roman front matter ends on page 14
(folio xii), the last body page is 143 carrying folio 129, and the Hebrew back
matter occupies 144-146. So countable = 146 - 14 - 3 = **129**, cross-checked
against the folio. The figure above was 130 before this pass; the difference is
the port and review-fix commits landing after it was written. Never quote
`pdfinfo` directly -- re-derive both offsets each time, as they move.

Separately, the `clean-thesis` characterisation written into `CLAUDE.md`,
`.clinerules/00-general.md`, `.clinerules/90-safety.md` and this bank's
`techContext.md` gotcha #5 said the branch had been "stalled since 2026-07-18".
That was true when written on the morning of 2026-09-06 and false by that
afternoon: the author merged PR #78 themselves at 14:11, moving `clean-thesis`
to `37c6804`. Re-verified 2026-09-09 -- that merge's tree is byte-identical to
`main@67a8e6d`, so the single commit `clean-thesis` holds that `main` lacks is
the empty-diff merge itself, and `main` has since moved 9 commits ahead
(`af6f0a3`). The *rules* were unaffected (`main` remains the sole source of
truth for `chapters/**`; do not push to `clean-thesis`; never merge a PR this
session did not open) -- only the supporting facts were stale. All four files
now state the durable form, "a downstream mirror that carries nothing `main`
lacks", instead of a commit count or a last-moved date, both of which go stale
the moment the author merges again.

## 2026-09-09 -- Copilot required-revisions pass (branch claude/copilot-required-revisions)

An 18-item Copilot review was relayed for action. **It was written against a
pre-port draft**: items 1, 5, 6, 8-fallback, 9, 10 and 11 were already satisfied
on `main` by PR #82, in several cases in almost the wording Copilot proposed.
Verify against the current text before acting on any further round of this
feedback.

Applied: 2 (identifiability -> channel-estimate reliability, five rendered
sites), 3 (two remaining family-agnostic/model-agnostic contradictions), 4 (BCJR
scoped by constellation), 7 (zero-error upper bound; exploratory-inference and
seed-coverage declaration), 12 (deployment footprint vs IoT suitability), 13
(section retitled), 14 (QPSK constellation), 15 (withdrawn-benchmark narrative
moved to the rendered appendix), 17 (assumptions-and-claims table in ch03), 18
(central claim scoped to the evaluated pipelines).

**Where Copilot was wrong.** Item 4 instructed that all statements saying BCJR
was unevaluated be removed. BCJR was run at QPSK and not at BPSK, so obeying
that would have asserted a benchmark that does not exist; each site was scoped
by constellation instead. Item 4 also named the abstract, introduction, summary
and Hebrew abstract as needing updates -- none of them mentions BCJR. Item 17's
premise that scope qualifications "appear repeatedly" does not hold: each
appears one to three times and each does local work, so the disclaimer-trimming
half of that item was not performed and no page was recovered from it.

**Three structural discoveries, each worth acting on separately.**

1. `\include{chapters/ak_response_appendix}` and
   `\include{chapters/appendix_f_review}` are **commented out** in
   `thesis/main.tex` (lines 413-414). Neither file renders. An item-15
   relocation into `appendix_f_review.tex` would silently have deleted the
   withdrawn-benchmark record from the thesis; it was caught by an undefined
   reference and re-homed in `appendices.tex`, which does render. Anything
   edited in those two files changes nothing in the PDF.
2. `api.crossref.org` is denied by this environment's network policy (403 at the
   proxy). **Item 16 is not done**: 53 of 64 bib entries carry no DOI, eprint or
   URL. DOIs were not written from memory and must not be. Needs a session with
   Crossref reachable.
3. 17 underscore-prefixed files sit in `thesis/chapters/` (`_ch04_methods.tex`
   and friends) and are included by nothing. One still holds the pre-port
   `t_{0.025, M-1}`. Harmless to the build, a trap for a future reader.

**Page count: 130 countable** (147 total - 14 Roman - 3 Hebrew, cross-checked
against folio 130 on the last body page, 144). Up one from 129: the
assumptions-and-claims table costs a page and the item-15 relocation moved text
within the document rather than out of it. Ten over the 120 limit.

## 2026-09-09 (later) -- revision history purged, abstract rewritten

**All revision-history residue removed from the manuscript.** 35 `\REV{}` blocks
across eight chapters, one dead `\AK{}` supervisor comment in a commented-out
ch02 line, and every rendered "an earlier version reported / superseded /
withdrawn / this item is closed / once only proposed" passage in ch06, ch07,
ch08 and the appendix. The withdrawn-QPSK-benchmark narrative relocated earlier
today was deleted outright rather than kept in an appendix: `main.tex` states the
policy explicitly at lines 409-414, that review-response material is "retained in
the repository for the audit trail but excluded from the final submitted
manuscript". In every case the *current* result and its scope qualification stay;
only the account of how the text got there is gone. A grep for the whole family
now returns nothing in any rendered file.

**A real miss in the earlier Copilot triage, now fixed.** Item 10 was classified
already-satisfied on the strength of ch09's careful wording. The categorical
sentence Copilot actually quoted lives in ch07 and was still there: "the learned
relay earns its place when channel memory exceeds roughly three and a half taps".
It now states the crossover as measured, at the stated architecture and counting
convention, between the evaluated three- and five-tap settings. Check every site
of a claim, not the one that reads best.

**Abstract rewritten: 695 words -> 381, five paragraphs.** Question, setup,
matched-channel result, unknown-channel result with the two boundaries, then the
bound on the claim. The coded study, the four-layer ladder enumeration and the
traceback-depth latency detail were dropped from the abstract and remain in the
body. `thesis/HEBREW_ABSTRACT_SYNC.md` is rewritten accordingly: the four-passage
delta it used to describe is obsolete, and the Hebrew abstract now renders a
superseded English text and needs replacing wholesale.

**Page count: 146 total, 13 Roman, 3 Hebrew, 130 countable** (folio 130 on the
last body page, 143). The shorter abstract saved a *Roman* page, not a countable
one, so the body is unchanged at 130 -- ten over the 120 limit. The assumptions
table added earlier today is the one countable page this session added; reverting
it returns 129.

## 2026-09-09 (later still) -- verifier repaired, README refreshed, mirror published

**The history purge broke verify_thesis_tables.py in two ways, both now fixed.**
`prose:qpsk-decomposition` lost its sentence because the deleted
withdrawn-benchmark paragraph carried *measurements*, not only narrative --
ch08 was left citing "1.073 against 1.090 bits per symbol error" with nothing in
the body reporting it. Restored in ch07 as corroboration, no reference to any
earlier version. The purge had also orphaned three ch07 paragraphs still
speaking of "the apparent reversal"; all three now stand alone.
`arch:relay-param-counts` fell 7 -> 5 because two cells came from a shape claim
inside a `\REV{}` annotation that never rendered; the floor is lowered with a
comment, and the drift test repointed at the appendix copy a reader can see.

**Lesson worth keeping: a source-scraping verifier counts text the PDF never
shows.** Part of its coverage was annotations. Deleting invisible markup is not
a no-op for the checks.

`tests/test_overleaf_project.py` asserted annotated mode preserves `\REV{}`,
which the source can no longer satisfy. Replaced with a direct `strip_rev` unit
test plus a mode-parity test -- the two modes now differ only in the blank lines
stripping leaves behind, so the two published bundles are equivalent.

**Status: verify_thesis_tables 526 cells / 0 inconsistencies / no shortfall / no
skips; provenance_audit passes; 249 tests pass.**

README corrected: test badge and two prose counts said 187 against 249;
"cooperative" replaced by "relay" (no direct source--destination path); the
"earns its place" phrasing aligned with ch07; a bibliography-identifiers
paragraph added; both Overleaf bundles documented. `thesis_preview.pdf` and both
bundles regenerated -- they were four days and two merged PRs stale, and both
bundles now report 0 annotations.

**Mirror published.** `Gilzuk/relaynet2-thesis` main advanced 714251c -> dc53f73
as a fast-forward, "Thesis at 6b1a0e1 (clean)": 55 files, new abstract, zero
`\REV`, 34 doi plus 2 eprint fields, and `thesis.pdf` byte-identical to
`thesis/main.pdf` (146 pages).

**Note the asymmetry:** the mirror now reflects branch
`claude/copilot-required-revisions`, which is NOT merged into relaynet2 `main`.
Until that branch merges, the published thesis is ahead of this repository's
default branch.

## 2026-09-11 -- clean-thesis removed from handling; main is the only target

At the author's instruction, `clean-thesis` is no longer part of this project's
workflow. The live rule files -- `CLAUDE.md`, `.clinerules/00-general.md`,
`.clinerules/90-safety.md`, `.github/skills/code-review/SKILL.md` -- no longer
name it at all. `main` is the sole branch this project targets.

**Verified before removing it, because the names invite confusion:**
`clean-thesis` (a branch in `Gilzuk/relaynet2`) and `Gilzuk/relaynet2-thesis`
(the Overleaf mirror repository) are unrelated. `git merge-base` finds **no
common ancestor** between `origin/clean-thesis` and `thesis-repo/main`, and
neither `scripts/overleaf_sync.py` nor `scripts/overleaf_project.py` mentions
`clean-thesis` anywhere. The publisher targets `overleaf-dist` (local staging)
-> `thesis-repo/main` and `overleaf/master`. Dropping `clean-thesis` therefore
cannot affect mirror publishing.

**Historical entries were deliberately NOT rewritten.** `techContext.md` gotcha
#5, `progress.md`, this file's earlier entries and
`e6_unknown_channel_results/README.md` still describe work done on
`clean-thesis` when it was the authoritative branch. That is what happened, and
the memory bank exists to record it. The code-review skill retains one sentence
telling reviewers those entries are superseded history, not current guidance, so
they are not flagged as defects.

The "never merge a pull request this session did not open" rule survives, now
stated generally rather than in terms of `clean-thesis`. PR #87
(`main` -> `clean-thesis`, opened from the UI) is the author's to merge or close.

## 2026-09-11 -- branch workflow fixed: main is always the baseline

Standing instruction from the author: **the baseline is always `main`; every fix
gets a new branch off `main`, and every branch gets a pull request.** Written
into `CLAUDE.md`, replacing two rules it contradicted -- the "assigned feature
branch" line (which named a single long-lived branch) and "do not create a pull
request unless the user explicitly asks".

What went wrong that this fixes: branches were carried across unrelated fixes,
so a branch whose PR had merged kept accumulating commits. That produced a
squash/replay mismatch needing a cherry-pick recovery, and twice a UI-opened PR
pointed at a base that could not deliver the work (`clean-thesis`), needing a
retarget. Branching fresh off `origin/main` per fix avoids both.

Also nuanced the "never merge a PR this session did not open" rule: an explicit
instruction from the author to merge overrides it. That happened with PR #89.


## 2026-09-14 -- second examiner review: twelve findings triaged, five PRs

The author supplied a chapter-by-chapter examiner review and asked for a triage
before any fixing. Twelve findings were verified against source; five branches
off `origin/main`, five PRs into `main`, one finding per theme.

**Substantive (changed what the thesis claims):**

- **PR #97** -- `tbl:layers`' layer-2 row cited `$0.0072$` as evidence that
  genie-CSI Viterbi is "ahead by 1--1.5 dB" while printing the MLP's `$0.0065$`
  in the same sentence. At 8 dB the means have crossed, so that cell is the one
  point in the sweep that cannot support the claim. The lead is horizontal; the
  row now says so and cites the 12 dB comparison instead. The section
  conclusion's "roughly 2--10 dB" range spanned the crossing and was corrected
  too. Separately, "near-optimal reliability" was still the residual QPSK claim
  against a 500x BER deficit ($0.0508$ vs $0.0001$ at 20 dB); both occurrences
  now state the deficit and keep only the cost-side claim.
- **PR #98** -- Methods said "BER values below this threshold are reported as
  0." Zero errors is not a BER of zero; the rule of three licenses only
  $3/n = 3\times10^{-5}$ on the canonical budget. Replaced, cited to Hanley and
  Lippman-Hand (1983). The policy was also never followed -- no table in the
  compiled thesis reports a literal zero BER, and Chapter 7 already used $3/N$
  bounds -- so Methods was describing a convention the thesis does not use.
- **PR #99** -- the rare-event stopping rule at 16--20 dB is biased, as the
  review said; extending to $10N_1$ cuts variance but $N_1$ stays random.
  `rare_event_estimator_bias.py` (new, registered in `provenance_audit.py`,
  writes to `results/`) measures it: **median 1.055x truth**, mean heavy-tailed
  and non-convergent at 2.0--2.5x, `P(estimate < truth) = 0.44`, 90% range
  **0.55 to 3.22x**. Inverted at the 16 dB cell that is
  $[1.5\times10^{-8}, 8.7\times10^{-8}]$ around the reported $4.79\times10^{-8}$.
  The point for a reader is the dispersion, not the small pessimistic median
  bias: three significant figures in the table are the arithmetic of 16 errors
  over 334,002,040 bits, not three figures of resolution. Table entry left
  unchanged -- re-rounding a published cell is the author's call.
- **PR #100** -- Chapter 2 claimed combating the Rayleigh diversity limitation
  is "the primary motivation for the relay architectures studied in this
  thesis". The canonical setup has no direct path, so nothing combines;
  Chapter 1 says exactly that, and the DF expression two lines below,
  $2P_e(1-P_e)$, is first order and so diversity order one. Rewritten to the
  real benefit: a shorter hop and higher per-hop SNR, bought with a second
  error opportunity.

**Copy-level (PR #102, findings B1--B7):** "Xavier" mislabelling LeCun's
$1/n_{\text{in}}$ (both now cited); a duplicated Introduction paragraph; the
composite section's $1.96$ against Methods' $t_{0.975,9}=2.262$ (the bands were
genuinely computed with $1.96$, so the text now records that they are ~13%
narrow rather than restating a convention that was not applied); "best of three
initializations" now named as selection bias; "no channel posterior exists" ->
"no channel estimate is available"; "matched-receiver bound" -> "reference",
Viterbi being sequence-ML not a BER bound; and "chosen in advance" separated
from Methods' "not prespecified", which concern the setup and the analysis
respectively and were never in conflict.

**Not defects.** Two review items did not survive checking. The `0.0000` cells
in `tbl:table43` are goodput, not BER, and are genuine zeros. And the
"chosen in advance" contradiction is a reading problem, not an inconsistency.

**Open after this round.**

- **Page budget regressed.** PRs #98 and #102 each add a page; merged, the
  thesis goes 136 -> 138 against a 120 target. The added material is a methods
  correction and two bibliography entries, none of it removable without undoing
  the fix. Reaching 120 still needs a structural cut, not prose compression.
- **H4 title inconsistency** (`ch03_objectives.tex` "Architecture convergence at
  an equal parameter budget" vs `ch09_summary.tex` "Equal parameter count
  eliminates architecture-dependent differences") -- not in this round; one line,
  own PR.
- **~23 further review findings** were not in working context when the triage
  was produced and remain unverified.
- `clean-thesis` deletion still needs one click in the GitHub UI (proxy 403s).
- 17 bibliography entries without DOI; needs a session with Crossref reachable.

## 2026-09-15 merge-resolution update

Resolved PR merge conflicts against `origin/main` on `codex_final_consistency`.
The newer matched-protocol Viterbi rows and deep-exposure high-SNR bounds are
now authoritative in the table and verifier; the prefixed consistency rerun is
retained as provenance.  Precision and strict-censoring checks remain active.
