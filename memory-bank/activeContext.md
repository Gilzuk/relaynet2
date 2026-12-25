# Active Context (update this file first, every session)

_Last updated: 2026-12-25_

### 2026-12-25: M3 unfamiliar channels, few pilots (experiments/m3_unfamiliar/): STOP
- Protocol 75c36831 with a stop rule. 10 dB, 10 and 25 pilots, three unfamiliar channel types: best classical trellis +33.1% above the known
  channel, neural channel estimate +1.7% [0.7, 2.7] worse than the classical one. Rule says stop this direction.
- 15 dB: neural -10.4% against the Rapp fit but +16.7% against plain LMMSE (comparison added after the test, labelled so).
- Room exists only when the amplifier law is wrong; the network's gain there changes sign with the pilot length. In the paper on both
  branches: paragraph in Section VI-E, Supplementary Section S28 (Tables S45-S46, Fig. S24); 18 + 34 pages. Abstract and cover letter now carry the bounded message (classical receivers first); e-mail to the supervisors drafted, not sent.
- Colab: hosted MCP at colaboratory.googleapis.com/mcp needs the author's own OAuth client; not connected, not needed after the stop.

### 2026-12-25: M2 is in the paper (relaynet2-paper, main and publication)
New Section VI-E "Comparison with stronger relays" (Tables VII, VIII) and Supplementary Section S27 (Tables S42-S44, Fig. S23). Article 18
pages, supplement 33. Study copied to `supplementary/dfe_study/strong_relays/` there; `paper_assets.py` generates tables, macros and
figure. Message now: the learned DFE beats linear and Volterra DFEs, loses to ViterbiNet and to a trellis with averaged branch values that
costs no more; decoding at the relay gains more than the equalizer. Unfamiliar channels with few pilots: done, see M3 above.

### 2026-12-25: M2 strong relay baselines (experiments/m2_strong_relays/)
- Why: the author (after a Codex suggestion, whose text is not available) objects that the paper compares with simple
  relays only and shows no real progress. Approved: three mandatory baselines. Protocol 68256490 before any test block.
- Uncoded destination BER at 10 dB: linear DFE .0389, Volterra .0345, network .0308, ViterbiNet .0218, learned trellis
  table .0197. Coded 5 dB block failures, same turbo destination: network forwarding symbols 99.8%, network + decoding
  21%, trellis + decoding 7.7%, trellis + turbo 0.2%, perfect relay 0.1%.
- Reading: the network beats symbol-by-symbol equalizers but loses to every trellis; decoding at the relay matters most.
  The table (64 numbers at L=7) costs no more than the network, so a reduced-state trellis has little room here.
  This withdraws the earlier recommendation to build one for these channels.
- Traps met in development: ViterbiNet online training forgets unvisited states (fixed with stored examples); the network
  trained at one SNR from one start is unfairly weak; its soft output is 2 atanh(q). Not in the paper. Open: few pilots,
  unknown or mismatched family.

### 2026-12-25: M1 pilot-only receiver selection (experiments/m1_pilot_selector/)
- Author's plan: train matched-family trellis and neural receivers, run TT/TN/NT/NN over two hops, train a pilot-only
  selector, compare with best fixed and oracle. Read as: 12 families = L 3/5/7 x T static/1000/50/2 of transfer/memory.py;
  the plan had no step five, taken as "train the selector". Protocol d0ed29af before any test block.
- Primary (10 dB, 48M bits): selector = TT in all 24,000 blocks, BER 0.019927, difference 0; per-block oracle 0.019808
  (-0.60%); channel oracle (4 other frames, no noise luck) +0.06% worse than TT. TT best in all 12 families at 5/10/15 dB.
  TN .026915, NT .026989, NN .033829. Same with 4 more receiver fits.
- 15 dB joint selector +9.6% worse than TT: training failure (softmax policy loss saturates in L=3), kept and explained.
  Positive control works (99.8% correct group). Not in the thesis or the paper. relaynet2-thesis not touched.
- Untested and more promising for a selector: unknown or mismatched family, where the trellis table is wrong.

### 2026-12-18: streaming FR1/FR2 experiment verified (supplementary/dfe_study/streaming/)
- Author ran a streaming relay benchmark with 5G NR slot deadlines (archive RelayNet_Streaming_FR1_FR2.zip, built on
  transfer200 at ca42e5e0 of chatgpt/ieee-saturation-revision; factory trials 400-599, 14 dB, 5/20/70 Hz,
  10 Msymbol/s synthetic stream, 46-input linear DFE vs NN2 = 2 tanh units, 94 weights). Archive committed unchanged.
- Every number in the author's tables matches the traces; nr_budget.py reproduces its CSVs byte for byte.
- Rerun on this container (rerun_container/): bit errors, locks and correct frames identical frame by frame;
  timing differs. One-slot deadline, learned: FR1 85-88.5% here vs 68.5-72.5% there, FR2 36.5-42% vs 8.5-17%;
  classical 99-100% vs 88.5-96.5%; pipelined 100% here vs 97-99.5% there (misses there = 2-8 ms host stalls).
- decompose.py: classical keeps pace (100.4 ns/symbol = the 100 ns period); NN2 needs 112 (here) to 117-119 ns
  (author) per symbol, so its backlog grows (234 / 324-368 us at burst end). Detection: NN2 - DFE correct
  frames +0.28 pp [0.01, 0.58] at 5 Hz, +0.08 at 20 Hz, -1.22 [-2.34, -0.38] at 70 Hz; at 70 Hz the
  quarter-coherence loss (-14.6 / -11.1 pp) is mostly timing. Median lock 512 symbols = earliest possible.
- Caveats for any paper text (VERIFY.md): pass rates are host properties; pipelining relaxes the deadline for both
  receivers; FR1/FR2 share one channel and Doppler grid (70 Hz = 22 km/h at 3.5 GHz, 2.7 km/h at 28 GHz); no
  Viterbi comparator. Paper and thesis not changed (author's word).
- Author asked for 10 Monte Carlo repetitions "to see if it is chance": repeat_timing.py reran the benchmark 10x here
  (same seeds; errors identical). Systematic: DFE 100.4 ns/symbol every run, NN2 never keeps pace (run medians
  101.2-111.5). Chance: NN2 one-slot pass 36-94% FR2, 81.5-100% FR1 on the same machine (DFE 98.5-100%); run speed
  ranks FR2 pass (Spearman -0.92); FR2 threshold 108.7 ns/symbol, FR1 126.6. Author's run outside all 10 in every
  cell. Pipelined >=198/200 always.
- Author then asked for new seeds: new_seeds.py (protocol committed first, c1362e51) ran trials 600-2599 (10 x 200,
  never-used channels/noise). NN2 - DFE correct relay frames: 5 Hz +0.16 [0.10, 0.23] replicated (9/10 runs +),
  20 Hz +0.03 [-0.06, 0.11] consistent, 70 Hz -1.86 [-2.22, -1.51] replicated (10/10 runs exclude 0). Post hoc
  (new_seeds_posthoc.py): relay BER higher for NN2 at all Doppler (5 Hz 1.86e-3 vs 1.63e-3, CI excludes 0):
  NN2 wins more trials, loses bigger; 96-97% of trials error-free at 5/20 Hz (87-91% at 70 Hz); per-run BER varies up to 70x.
- Author: "I don't want to depend on actual run time, only simulated run time." sim_timing.py: op counts from
  stream.cpp (slots = mult/add/compare/MAC; DFE 147/symbol, NN2 264, frame decode 6464 = 16/symbol; tanh, div 4)
  + model processor S slots/s, same chunks/look-ahead; no wall clock. Deterministic: deadline met by all trials or
  none. Needed speed (G slots/s) DFE vs NN2: keep pace 1.63/2.80, FR1 one-slot 1.26/2.19, FR2 1.48/2.55,
  pipelined 0.71-0.77/1.23-1.34; ratio 1.73 (1.63-1.90 over tanh/div 1-16). Detection-only in-time diff when both
  keep pace: +0.17 / +0.03 / -0.59 pp (5/20/70 Hz, 2200 trials). frame_errors.py rebuilt per-frame errors for
  600-2599 by batch decoding (matches new_seeds totals). Wall-clock hosts = 2.35-2.77 G slots/s (cross-check only).
- Author: "test a network with fewer weights at 1.0x the operations". small_net.py (protocol 68cbff93 committed
  before any run): NN22 = 2 tanh units x 22 inputs = 46 weights, 144 slots/symbol vs DFE 147 (0.98x; 5D+22+V+2T).
  Same kernel/steps, nothing tuned. Six 22-input layouts, selected on trials 400-599 (B and F tied exactly, rule -> B:
  y[t-1..t+6] + 6 decisions); tested on 600-2599. Correct relay frames NN22 - DFE46: 5 Hz +0.08 [-0.02, 0.16],
  20 Hz -0.04 [-0.14, 0.06] (both as good), 70 Hz -1.84 [-2.21, -1.50] (worse). BER worse at all three. NN22 = NN94
  at 20/70 Hz (70 Hz loss is not size), loses NN2's 5 Hz edge (-0.08 [-0.18, -0.02]). Timing 0.94-0.98x DFE (tanh<=4
  slots), 1.12-1.13x at tanh 16. Post hoc (small_net_posthoc.py): layout F same as B; a linear DFE on the same 22
  inputs (75 slots) beats DFE46 at 70 Hz, +0.66 [0.50, 0.84] pp, BER 3.37e-3 vs 4.62e-3 -- hypothesis only.
- Author: "check why the DFE improves with fewer inputs". dfe_inputs.py (protocol c9638037 first), new trials
  2600-4599. Replicated: DFE22 - DFE46 +0.68 [0.51, 0.88] pp at 70 Hz (10/10 runs), 0 at 5/20 Hz. Cause, by the
  protocol rules: mostly adaptation speed (M1): NLMS divides mu by E; 12 decisions give 12 of E=20.3 (DFE22 E=9.9);
  DFE46 at mu 0.1 (same mu/E) closes 0.72 [0.64, 0.81] of the gap; gap grows along the burst (+0.22 frames 1-5 ->
  +1.23 frames 30-38). Which inputs (M3): fewer decisions 12->6 gives +0.63, shorter sample window +0.05 (n.s.).
  Decision errors (M2) not the main cause: genie gap still +0.39 [0.28, 0.50]. At equal mu/E DFE22 still +0.10-0.19
  at all Doppler. Best steps at 70 Hz: 0.2 (D46, 97.87%), 0.1 (D22, 98.26%); larger steps cost at 5 Hz. D-sweep
  at 70 Hz is an inverted U peaking at D=16-22. Archive's DFE46 is not the best linear baseline at 70 Hz.
- Author: "yes" to network vs DFE22 with per-Doppler step. tuned_steps.py (protocol 30ef7c33 first): every receiver
  (DFE22, DFE46, NN22, NN94) tuned on trials 2600-4599 over mu {0.0125..0.2}, tested on new 4600-6599. Chosen (5/20/70):
  DFE22 .0125/.05/.1, DFE46 .025/.05/.2, NN22 .05/.05/.2, NN94 .025/.05/.2 (networks at grid edge at 70 Hz, still
  rising: untested beyond 0.2). Primary NN94* - DFE22*: 5 Hz +0.14 [0.06, 0.23] better (BER diff n.s.), 20 Hz +0.03
  equal (BER worse), 70 Hz -2.36 [-2.83, -1.91] worse (BER 10.45 vs 2.94e-3). Cost 264 vs 75 slots (3.5x).
  DFE22* - DFE46* +0.50 [0.34, 0.67] at 70 Hz (third replication). Tuning helps NN94 +0.80 at 70 Hz, DFE22 +0.23.
- Author: "check at every SNR up to 20". snr_sweep.py (protocol 8eca7ce4 first): 0-20 dB in 1 dB steps, steps tuned per
  SNR x Doppler x receiver on 2600-3599, test 6600-8599; 14 dB reproduces tuned_steps. NN94* - DFE22* correct frames:
  5 Hz worse 0-7 dB (to -4.26), better 9-16 dB (peak +0.67 at 10 dB), equal 17-20; 20 Hz worse 0-8 (to -4.64),
  better 10-14 (peak +0.39), equal 15-20; 70 Hz worse at all 21 SNRs (-7.11 at 5 dB to -0.32 at 20 dB). BER never
  lower for NN94 (worse 53/63, equal 10). DFE22 > DFE46 at every SNR at 70 Hz. Networks' step at grid edge 0.2 at
  70 Hz from 11 dB. Figure snr_sweep.png (snr_sweep_plot.py from CSVs).
- Author: "smallest transformer encoder, small heads, with and without mask". online_harness.py = batched PyTorch
  online receivers (same normalized-gradient rule as the kernel; reproduces C++ DFE22/NN22 frame for frame).
  tiny_transformer.py (protocol 9c67f485 first): 14 tokens of the 22 inputs, d_model 4, 2 heads x 2, 1 layer, FF 8,
  pre-norm, zero read-out over all tokens, 241 params, ~22,182 slots/symbol (~300x DFE22). Tune 2600-2799, test
  4600-6599. Correct frames vs DFE22*: TF_full -0.43/-0.84/-4.81 pp, TF_causal -0.71/-1.27/-5.66 (5/20/70 Hz, all
  CIs exclude 0, 0/10 runs +); worse than NN94* too; BER worse everywhere; no mask beats causal mask (+0.29/+0.43/
  +0.84). Step at grid bottom 0.0125 at 5/20 Hz (smaller untried). Results commit after 9c67f485.
- Author: "and also lstm block". tiny_lstm.py (protocol d0dc6f70 first; online_harness.py unchanged, models
  registered from the script): LSTM (one direction) and BiLSTM over the same 14 tokens, hidden 4/direction, state
  reset each symbol, forget bias 1, zero read-out; 185 / 369 params, 11,542 / 23,070 slots. Unit check vs
  torch.nn.LSTM 2.8e-17. Same tune/test trials; compares with DFE22*, NN94*, TF_causal*, TF_full*.
  First run stopped by a container restart (12/18 tuning jobs, nothing looked at); per-job cache added (0ba90020),
  rerun from scratch, 45 min. Correct frames vs DFE22*: LSTM -0.32/-0.53/-3.21, BiLSTM -0.21/-0.33/-1.77 (all CIs
  exclude 0, 0/10 runs +); BER worse everywhere. vs NN94*: LSTM worse at all; BiLSTM worse at 5/20 Hz but +0.59
  [0.17, 1.02] at 70 Hz (8/10 runs). LSTMs beat same-width transformers everywhere; BiLSTM > LSTM everywhere.
  70 Hz ranking: DFE22 98.33 > DFE46 97.84 > BiLSTM 96.56 > NN22 96.05 > NN94 95.98 > LSTM 95.12 > TF_full 93.52 >
  TF_causal 92.68. This limits the "more parameters = slower tracking" reading (369-param BiLSTM beats 94-weight NN).
  Tuned mu interior except LSTM 20 Hz (3-way tie, BER rule -> 0.0125).

### 2026-12-19: R3 of the IEEE paper for TMLCN, in relaynet2-paper (0c78014)
The author answered "Fix all" to four suggested paper changes (from another Claude chat, relayed with
the author's Allow). All four were made in Gilzuk/relaynet2-paper, not here; this branch's paper is
still R2 in IEEEoj.
- **Format:** IEEEtran journal for IEEE TMLCN. The TMLCN guidelines
  (comsoc.org/publications/journals/ieee-tmlcn/policies-guidelines) point to the IEEE Template
  Selector article template, give no page limit, and say the journal is hybrid (APC only for open
  access: US$2160 for 2026 submissions). 15 + 31 pages (R2 17 + 34). Question headings use
  `\qheadend` because IEEEtran adds a colon to run-in headings. `build_R2.sh` is now `build.sh`.
- **IIoT test dropped:** the six measured industrial CIRs (public GitHub data, never cited or
  licence-checked) are removed from main text, Table S18 and the supplement, with replay.py,
  replay.npz and replay_summary.csv. mobile_report.py rerun: CSVs and PNG byte-identical, PDF only
  CreationDate. Only the IIoT numbers left the PDFs (checked by number-set diff of pdftotext).
- **AI disclosure:** responsibility sentence added.
- **Availability:** cites relaynet2-paper (new bib key `relaynet2paperrepo`) for the study code,
  counts and sources; relaynet2 for history, thesis code and the protocol commits.
- **Found and fixed:** relaynet2-paper's first commit lacked main.bbl and supplementary.bbl because
  paper/ieee/.gitignore ignores *.bbl (relaynet2 force-added them). A fresh clone now builds.
- Then (70b690d), reading the paper with the author: abstract opens with the problem and the three
  destination criteria; introduction gains "Problem and scope" and a numbered contributions list.
  No number changed. 16 + 31 pages. Not cited but in refs.bib: Bergel2023RelaysAsNeurons,
  BergelICASSP2024, Akdemir2024DLRelaySelection (learned relay work a reviewer may raise).
- Then adbb721 + da86e59: abstract rewritten in the author's voice (author: "written like a machine";
  compared with highly cited abstracts, which carry 0-3 numerals vs our 18); one numeral, 249 words.
  Acronyms defined once then used (author's request), audit of main.tex body clean except names.
  Lesson: `build_site.py | tail` masked the guard failure; use `set -o pipefail`.
- Then 38516fe, order of the impairments (author asked whether classical nonlinear equalizers can
  learn, then noted that a transmitter amplifier comes BEFORE the channel). The composite model
  (ISI -> Rapp -> noise; thesis ch07 composite uses the same order) is now stated as a stylized
  benchmark, like a bent-pipe transponder with small uplink noise. Key facts: with the amplifier
  ahead of the channel BPSK only sees gain g_A(1)=0.768 (channel stays linear, nothing to learn);
  after the channel 61% of amplitude kept when paths add, 99% when they cancel; inverting g_A then
  a conventional DFE gives coefficients (0.374, 0.247) = 0.88/0.83 of linear vs Prop 1's 0.57/0.58;
  Prop 1 needs noise AFTER the amplifier (noise before -> inversion is ML). Abstract: networks
  'learn a nonlinearity from data without modeling it' (old 'classical design ignores' was wrong).
  Limitations added: transmitter order and fitted Volterra/Bayesian DFE not studied. Saleh-Salz
  1983 cited; 'compression' -> 'saturation' x3. Macros from make_review_assets.py (asserts Prop 1
  closed form = review_checks coefficients). No simulated number changed; 16 + 31 pages.
  Author asked me not to agree with every proposal: I had recommended a receiver-front-end
  'constructive interference' framing, then withdrew it (noise placement and A=1.2 do not fit a
  receiver). Thesis ch07 carries the same caveat; not edited (needs author's word).
- Then fdec0ad (author: "the model is filtering, then amplifying, then phase rotation and noise, so
  why not"): composite model now read as a TRANSMITTER: band-limiting filter causes the ISI, then
  its amplifier saturates, then flat channel (phase) and receiver noise. This is physical, and puts
  the noise after the amplifier, so Prop 1 is the physical case. 38516fe's "stylized benchmark" and
  "multipath followed by amplifier saturation" wording reverted (abstract/intro back to "saturating
  amplifiers and multipath"; abstract 248 words). Stated stylized parts: symbol-rate filter as strong
  as a first-order low-pass at 0.11 x symbol rate (taps 1, 0.5, 0.25), taps redrawn per block (device
  spread, unknown to receiver), low-cost source without predistortion. Limitation: predistortion and
  fitted Volterra/Bayesian DFE not compared. New macro rvRcBand. Under this reading thesis ch07's
  "3-tap ISI, then a saturating power-amplifier nonlinearity, then phase, then noise" is consistent;
  at most it needs "ISI from transmit filtering" (author's decision; not edited).
- Author (2026-12-19): defense finished and thesis submitted, so the thesis is never edited again.
  The IEEE paper may build on the thesis models or on new ones. Open candidates for new work: a
  classical nonlinear equalizer fitted to the same data (LS Volterra DFE), transmitter predistortion,
  an oversampled pulse-shaped transmitter model. None started.
- Author (2026-12-20): use the thesis as the baseline for submission. Verdict given: the thesis order
  (ISI, then power amplifier, then phase, then noise) is physically justifiable as transmit filtering
  before the PA (radial Rapp commutes with phase rotation, so only filter-before-PA and noise-after-PA
  matter); stylized parts already stated in the paper.
- Then 560009b, Section II read with the author: added 'Learning in relay links' (Bergel 2023/2024,
  Akdemir 2024, Jin & Kim 2019 IEEE Access), neural decoders (Nachmani 2016, Gruber 2017, Kim 2018),
  'Selective adaptation' (Gollamudi 1998 SM-NLMS, Diniz 2018; our skipping rule belongs to this family),
  classical nonlinear equalizers fitted to data (Falconer 1978 Volterra, Biglieri 1984). Intro claim
  now 'Most learned detectors ... single link'. Contribution 1 claims the closed form of the Bayesian
  DFE decision. ViterbiNet given a reason as next comparison. All refs checked against bibliographic
  records. 16 + 31 pages.
- Then 895c3cc, contributions rewritten with the author: opens 'We propose no new receiver
  architecture'; the contribution is a matched assessment at the destination of where a compact
  network pays off, plus the analysis of where it helps. Four claims (destination evaluation with
  matched baselines; why learning helps under saturation; how much, and that a short trellis with
  the amplifier law helps more; where it is worth its cost: step control, 'about 6%' more arithmetic).
  At the author's request few numbers, sections referenced instead. Author declined, for now, to
  refocus the paper on replacing Volterra predistortion with a small NN (possible follow-up paper).
  Main text 17 pages (refs [47]-[49] spill onto p.17) + 31.
- Then 44df033, Section III read with the author and checked against the code (all model facts
  match). Fig. 1 h_1/h_2 clash with the taps fixed (hop 2 coefficient c_k, eq. (2)); III-A whole link,
  III-B first hop; Rapp p = 1, input backoff 1.6 dB, constant block phase stylized, linear relay
  transmitter, 19,790 scored bits per block; sigma^2 = 1/(2 gamma). Effective SNR: the paper quoted
  the 50-block sweep's measured values (1.09/3.96/6.71/8.83 dB) for a quantity it defines as a family
  average; make_review_assets.py now computes the exact averages 1.15/4.01/6.75/8.85 dB (asserted
  within 1% of review_checks' sampled P_A), used in VII-A, the supplement text and tab_review_saturation
  'Eff.' column; the sweep table keeps measured values, labelled. No BER changed. 17 + 31 pages.
- Then bda0d58, Section IV re-derived with the author. Key finding: Proposition 1's coefficients are
  the correlations E[z_k s_{k-l}] (Bussgang gains; Bussgang 1952, Demir & Bjornson 2021 cited), so the
  ML one-sample decision is the conventional DFE with effective taps and a one-sample LS DFE converges
  to it; damping is what any LS fit gives, so it does not explain why the network beats LS (that gain
  must come from elsewhere, e.g. the 11-sample window; not claimed). Contribution 2 retitled 'Why
  fitting the receiver to data helps'. Normalized damping 0.79/0.80 (ML) vs 1.21/1.14 (inversion).
  ML uses the current sample only, no decision delay (Sections II, IV-B). Penalty bound moved to the
  supplement (1.13 at the reference point, i.e. vacuous). Refs [41]-[51] now spill onto p.17.
- Then d2c7cf5, Section V checked against the code (all training/architecture facts match). Table I
  'Ahead' column added (5/5/5/5/0/0/5/0/0/block); h0bar = 1/||(1,0.3,0.2)|| = 0.941 defined; unreported
  first-order DFE removed from the text.
- Then e3aebb1, Section VI checked against the data (all numbers matched the CSVs). 'learned/LS
  feedback' -> 'the learned DFE'/'the LS DFE' (same inputs, so 'feedback' named the wrong difference).
  New supplementary/dfe_study/ls_feedback.py (REGISTRY row) retrains the Study D LS DFE (seeds
  11/22/33, no test data) -> ls_feedback.csv: its feedback as thresholds on z_k is 0.24-0.28 and
  0.14-0.16 (\rvLsFb macros), damped like Prop 1 (0.242, 0.172), far from physical (0.427, 0.299); so
  the learned DFE's further gain is its nonlinear decision function (window use not isolated).
  VI-A: analytic DFE 0.03817 trails LS 0.03738 (sees 5 future samples); exact-tap nonlinear DFE
  0.03445 decides from the current sample alone, close to the learned DFE 0.03474; 0.10193 =
  over-cancellation. D2 duplicates of Section V trimmed. check_numbers.py now reads the thesis from
  THESIS_REPO (default ../relaynet2) and runs in relaynet2-paper (340 numbers, 108 not verbatim,
  thesis c0294832). 17 + 31 pages; refs [35]-[51] now spill onto p.17 (was [41]-[51]).
- Then c8267af, Section VII checked against the data (all numbers matched: review_checks_2 Part T,
  partial_csi.csv, stress_summary.csv, mobile_summary.csv, small_summary.csv, adapt.cpp). Fixed: the
  dangling 'six industrial recordings' sentence (left over from the removed IIoT test) now describes
  the CA02 replay; 300 Hz ranking names differential detection (0.16620) second; 0 dB reversal says
  tracking trellis 0.44908 vs learned DFE 0.43629; strong-saturation sentence gives its conditions
  (fixed 10 dB effective SNR, A = 0.45, 1,000 fresh blocks) and that the nonlinear DFE wins on mean at
  A = 1.2, 2.4 and without saturation; 1/8 prior weight = best of four tried, about the nominal taps'
  0.01404. 17 + 31 pages; refs [30]-[51] now spill onto p.17.
- Then dbd010f, Section VIII checked against the data (all numbers matched; Table VII's 24 entries
  recomputed from codedgrid_*.npz inside experiments_teaching.zip). Table numbers in the built paper:
  VII service targets, VIII one frozen hop, IX factories, X CA02; Figs 6 coded, 7 robot, 8 reacq.
  Fixed: factory window test now states its answer from width_factory_summary.csv (paired, same 200
  fresh trials, 14 dB: NN2 18-33 -> 0.12-13.6, DFE 0.71-18.9 -> 0.24-8.6, x1e-3, all intervals < 0);
  coded-chain look-ahead (112 of 129 samples) applies to both receivers; defined gradual Echo64
  (70 Hz both hops), sensor/gateway = hop 1/2, short adaptive DFE = 11 samples + 2 decisions.
  provenance_audit.py: 15 Section VIII rows, 47 outputs, all ok (timing.py -> timing.csv still
  unregistered; check with Section IX). 17 + 31 pages; refs [29]-[51] spill onto p.17.
- Then 3a053b7, Section IX checked against the data (all numbers matched: 16/171 multiplications,
  0.24 dB at BER 0.05, Table XI from adapt_summary.csv + adapt_time.csv, Table XII from
  timing_medians.csv, ratio 1.57, svc int8 values, wide_*.npz). Fixed: 8-bit sentence gives the
  floating-point baseline (Echo64 14 dB 0.000579 -> 0.000689); wider weight range costs Echo64
  (0.000722) while fixing TDL-C (0.01677); Table XI caption = median ns/symbol over 50 blocks, BER
  over 200. REGISTRY rows for timing.py and wider.py. 17 + 31 pages; refs [27]-[51] on p.17.
- Then 742080d, Section X checked against the data (all numbers matched; streaming/paper_assets.py
  reproduces its macros and tables byte-identically). Fixed: Table XIII's static LOS gateway added no
  errors (dest BER = relay BER, now said); 70 Hz readiness counts are the 120 x 60 m hall; ns/symbol is
  measured to the last ready frame (DFE 100.4 = within 0.5% of the arrival rate); 'only the two-unit
  networks exceed DFE-22' -> 'with paired intervals above zero' (46-input DFE also leads on point
  estimates at 5 Hz); 'leads all eight' -> 'the other seven'; step control also vs the classical VSS
  rule (-134, [-373, 0.4] per million: not resolved); skipping alone raised BER vs every-symbol updates
  ([11, 73]) and the neural gate's difference from every-symbol updates is unresolved ([-62, 18]).
  17 REGISTRY rows for transfer200/{matched_relay, streaming_nr, residual_pilot, step_control,
  adaptive_qos, pareto, nr_side, early_stop} and paper/ieee/qos_fig.py, all ok.
- Then b10b3aa, Section XI + Acknowledgment + Data availability: untested baseline is 'a Volterra DFE
  or the Bayesian DFE of Proposition 1 with estimated taps' (Section VI evaluates it at fixed midpoint
  taps); closing paragraph notes the VSS result; 'R2 archive' (internal name) removed. The seven cited
  protocol commits exist here. 17 + 31 pages; refs [20]-[51] now spill onto p.17.
  The section-by-section reading is complete. Page length: no trim needed. The IEEE 2026 APC list gives
  TMLCN (fully OA, $2,160) no overlength charge or page allowance; the 16-page target was our own.
- Then 2b78455, submission pass: contribution 4 qualified (recovers skipping's errors for ~6% more
  arithmetic; gain over classical VSS not resolved); Study D/D2 defined at first use; headers and PDF
  metadata say 'Manuscript submitted to IEEE TMLCN' (no internal 'R3'); site says 'prepared for
  submission'. 17 + 31 pages. The paper is ready to submit. Left to the author: corresponding-author
  e-mail in the author footnote (kept out of the repo by rule), make relaynet2-paper public (cited in
  Data and Code Availability), ORCID at submission, upload at ieee.atyponrex.com/journal/MLCN.
- 2026-12-21, venue length check (assessment only, paper unchanged). ComSoc pages: TCOM and TWC cap
  submissions at 13 double-column pages INCLUDING references (TCOM adds 10 pt, 1-inch margins; papers
  'significantly exceeding' are returned before review); revisions capped at 16. Mandatory $220 per final
  page beyond 10 (non-OA); OA APC $2,995 for 2027 submissions on top. So the 17-page paper cannot be
  submitted there as is (voice-call '$1,540 for 17 pages' is not an option). With 1-inch margins the
  paper measures 19 pages (scratch build). No IEEE OA agreement found for TAU (library lists other
  publishers). Advice given: stay with TMLCN; if cost decides, a 13-page TWC version (move VII-B/C,
  VIII industrial/pilot, Fig 9, coded check to the supplement) rather than 10 pages (~43% cut, loses
  the limits section and most evidence for contributions 1 and 4).
- 2026-12-21, clean publication branch (user: 'a branch for a clean publication with the paper and the
  experiments that appear in the paper, not the intermediate steps'): relaynet2-paper branch `publication`,
  orphan root commit e5a3375 (no history), 658 of main's 719 files. Kept: paper/ieee (sources, PDFs, figures,
  make_figures/secondary/qos_fig, site), docs, and every experiment the paper or supplement reports, each
  folder whole (scripts, C++ kernels, protocols, checks, archived counts) so the cited paths and VERIFY.md
  stay valid. Dropped: CLAUDE.md, provenance_audit.py, check_numbers.py, EXPERIMENTS.md and the old paper
  README (revision history), deck figures and their scripts, the old DFE-supplement figures, validation_note/
  (standalone note; its module stays, make_paper_assets imports it), the residual-pilot decomposition
  (diagnose/split, not reported) and step_control/periodic + event (follow-ups, not reported). New root
  README with a generated figure/table -> file -> script map; new paper/ieee/README; dfe_study README
  rewritten without deck/draft history; REPRODUCE.md and the page template de-referenced; build_site REF
  = publication, docs rebuilt (--check ok). Verified: both PDFs build from a clean export, 17 + 31 pages,
  text identical to main's; 40 analysis/asset steps rerun on archived data in exports of publication and
  of main: same outcomes, CSV/TeX outputs byte-identical to the archive, figures identical between the two
  reruns apart from PDF dates (they differ from the archive only by this machine's font rendering).
  main untouched. Still for the author: make `publication` the default branch (or remove main/thesis-code)
  before making the repo public; relaynet2 must be public too for the cited protocol commits. A separate
  branch `thesis-code` (dd6b616, another session) adds make_figures.py's two inputs; not folded in.
  Default-branch switch: the user said yes, but this container's GitHub proxy refuses repository
  settings writes (PATCH repos/... -> 403), so the default is still main; the author switches it in
  GitHub (Settings -> General -> Default branch -> publication).
  GitHub Pages: not enabled on relaynet2-paper (API has_pages=false), so no site is live. The page
  on `publication` (docs/, links and clone command point at publication) is current: build_site
  --check ok, local links resolve. To serve it the author picks Settings -> Pages -> Deploy from a
  branch -> publication, /docs (the Pages settings API is blocked from this container). GitHub docs:
  Pages for private repos needs a paid plan (Free = public repos only), and such a site is public on
  the internet even while the repo is private; private publishing needs an Enterprise Cloud org.
  Page fix on publication (ce7998a): dropped the draft labels 'Revision 2 addition' (streaming
  section, now 'Streaming benchmark . exploratory') and 'revision 3' (BibTeX note, now 'Author
  manuscript'); PDFs and figures unchanged, build_site --check ok. main's page still has them.
  Page restructured on publication (a084829, user: 'summarize each section but keep its structure',
  no PDF embed): one block per paper section I-XI under the paper's headings and subsection
  headings, about 5,600 words (paper 14,700); 7 figures (paper Figs 2, 3, 4, 6, 7, 9 and S22; Figs 3
  and 4 newly added to FIGURES in build_site.py) and Table XIV. Number guard passes; paper and
  supplement unchanged. main's page is still the old short version.
  Alignment fix (81ec487, user: text and images not aligned): one centered 46rem column for text,
  figures and tables (measured: every band spans x=272..1007 px at 1280 wide), stacked hero,
  full-width question cards, figures open full size on click; no horizontal overflow on a phone.
- Open: relaynet2-paper is private, so the cited URL does not resolve for reviewers until the
  author makes it public; author biographies are not added (TMLCN page does not ask at submission).

### 2026-12-19: clean repository Gilzuk/relaynet2-paper (private) for the IEEE paper
- User: "create a clean relaynet2-paper repo" (asked whether to add the paper to relaynet2-thesis: no). Created by
  the user from the offer form; attached with add_repo; first commit 9f578d8 on main, 722 files, ~92 MB, no history.
- Contents: paper/ieee/, supplementary/dfe_study/ and the docs/ page files, byte-identical to this branch at
  6986d1b2, paths unchanged (the LaTeX reads ../../supplementary/...). New: README.md (layout, build, origin),
  CLAUDE.md (rules), .gitignore; provenance_audit.py = this repo's, REGISTRY filtered to scripts present (293
  outputs ok); build_site.py REPO = relaynet2-paper, REF = main (page rebuilt there; this branch's page unchanged).
- Verified there: build_R2.sh-style pdflatex x3 with -recorder -> 17 + 34 pp, 0 undefined, no input outside the
  repo, pdftotext identical to this branch's PDFs (committed PDFs are the original bytes); paper_assets.py
  reproduces the five stream_* files byte for byte; build_site.py --check passes; audit exit 0.
- Left as is: the paper's Data and Code Availability still cites relaynet2 (and its protocol commits, which exist
  only in relaynet2's history); check_numbers.py and make_figures.py need a relaynet2 checkout. No licence file.
- Changes to the paper should now go to relaynet2-paper; this branch keeps the history.

### 2026-12-19: "push all" and relaynet2-defense-notes
- User: "Push all don't leave anything u pushed". Pushed to relaynet2-defense-notes (public): e575793 on main (538
  Google narration takes of the English talks, ~700 MB, defense/video/cache/) and archive/v29-contents-on-v28 (the
  superseded first V29, 2c3cacd). The user then said the request was only about the IEEE paper; asked whether to undo,
  they answered "No make it private". Visibility change is blocked by the proxy here (403); the user changes it in
  GitHub: relaynet2-defense-notes -> Settings -> General -> Danger Zone -> Change visibility -> Make private.
- Scope rule from now on: "push" requests in this thread mean the IEEE paper (relaynet2 branch) unless the user names
  another repository.

### 2026-12-19: progress check of ChatGPT's parallel work
- User: "In parallel ChatGPT works also can you check it progress". Fetched every branch: nothing newer than R2
  00431e08 (chatgpt/ieee-saturation-revision, 2026-12-19 00:00), already merged here in c24c566a; chatgpt/hybrid-dfe
  unchanged since 2026-12-12. Open PRs: only 191 (Overleaf sync). Work ChatGPT has not pushed is not visible here.

### 2026-12-19: research web page for the IEEE paper (docs/)
- User: "Create a research web page on this paper in git". docs/index.html, generated by
  paper/ieee/site/build_site.py from site/template.html: abstract + keywords copied from main.tex, streaming numbers
  from figures/stream_values.tex, Table 14 rows from figures/stream_table.tex, 5 figures rendered to docs/figures/*.png
  (pdftocairo 220 dpi), main.pdf + supplementary.pdf copied to docs/paper/. Build fails on any page number not in
  main.tex/supplementary.tex/the two generated files; --check exits 1 when docs/ lags the paper. REGISTRY row added.
- Self-contained (no CDN, no external fonts), light/dark, mobile checked with Playwright. User chose to go live
  from this branch now: repository links and the clone command point at REF = claude/porting-md-file-l6xzsr in
  build_site.py (5 of the 6 linked files are not on main yet). After this branch is merged to main (no open PR
  for it: PR 191 is the unrelated one-commit Overleaf-sync fix) and Pages moves to main, set
  REF = "main" and rebuild. GitHub Pages is not enabled (has_pages false; POST /pages is blocked by the proxy here):
  the user enables it in Settings -> Pages -> Deploy from a branch -> claude/porting-md-file-l6xzsr, /docs.
- Rule: after any rebuild of main.pdf/supplementary.pdf, rerun build_site.py in the same commit.

### 2026-12-19: streaming trials merged into the IEEE paper (author's R2)
- User: "Merge it with the ire paper as another trails". The author's branch had moved on to R1 ca42e5e0 and R2
  00431e08 (IEEE OJ, "Compact Neural Equalization and Decoding in Nonlinear Two-Hop Links", 16 + 32 pp), which
  already reports one host run of the streaming benchmark (Table S37, FR1/FR2 counts). Merge c24c566a takes R2 as
  base (main/supplement/secondary.py/relay_comparison.pdf theirs; refs.bib both; our mobility font pin kept).
- Added: main Section X-B "Streaming trials with counted operations" + Table 14 (8 tuned receivers, 14 dB),
  conclusion sentence, AI disclosure (Claude wrote the streaming code), data availability (protocol commits);
  supplement S25 with Tables S40 (G slots/s) and S41 (paired diffs vs DFE-22) and Fig. S22 (SNR sweep). All numbers
  are macros from paper_assets.py (REGISTRY row). Build: bash paper/ieee/build_R2.sh -> 17 + 34 pp.
- Corrections found while writing: at 5 Hz NN2-22 also beats DFE-22 (+0.08 [0.01, 0.15]) and the tuned BER
  differences at 5 Hz are unresolved (VERIFY.md "Not supported" line fixed); the author's run is outside the ten
  repeats in every one-slot and per-symbol-time cell, not every cell (one pipelined cell inside).
- Abstract unchanged (author's call). This branch has no open PR (216 commits ahead of main, 2026-12-19); PR 191
  is claude/overleaf-sync-keep-published, a separate one-commit fix, still open, not merged.

### 2026-12-18: feedback on the author's focused paper, second merge and fixes
- Author uploaded RelayNet_IEEE_Mobility.pdf (= paper/ieee/main.pdf at origin/chatgpt/ieee-saturation-revision
  13b0bb41, 14 pp): focused rewrite plus 10 same-day commits (8fbdef0..13b0bb4) with 200 D2 training runs,
  16-point sweep and genie bound, gain decomposition (Prop. 2), two-hop cascades, nonlinear Viterbi, imperfect
  CSI, stress/CPU timing, decision-directed adaptation, held-out and eight-profile mobility, IIoT CIR replay.
  All headline numbers checked against committed CSVs (Viterbi 0.01404 vs 0.02185 = -35.8%, SNR saving 0.24 dB
  [0.209, 0.265], 22.89% x 0.3645 = 8.34% vs 8.37%, 191/200, genie 0.02487, cascade 22.73%). Prop. 2 and bound
  (10) derivations correct.
- Feedback given (Hebrew): headline is now that a nominal 4-state Viterbi beats learned feedback; follow-ups are
  exploratory per their own README; data availability lacked commits; IIoT data uncited; unpublished
  self-citation [2]; tooling did not cover transfer200; typography, terminology and figure-style issues.
- Author said "yes" to fixing what I could. Merge c3c259e5 takes their text (and their exact-tie fix in
  review_checks_2.py: 156 MLP-lower blocks + 1 tie, S2 on 843/999). Follow-up commit: Table X + Viterbi
  (11 mult vs 171; CPU 21.3 vs 216.8 ns/symbol), exploratory labels, data-availability commits, ref [2] dropped,
  20 dB digits and eq. 13 moved to the supplement, hyphenation, damped -> fixed, sans fonts and shared colours,
  REGISTRY rows for all transfer200 scripts, check_numbers reads transfer200. Main 14 pp, supplement 20 pp.
- Author asked "what is happening to the text": Figs. 4 and 11 had been regenerated in Inter (this
  container's /etc/matplotlibrc default), embedded as OpenType CFF that some viewers garble. Both scripts
  now pin DejaVu Sans. Gotcha: any figure script here must set font.family explicitly; check with
  `pdffonts` for "Mismatch" or "Inter" before committing figures.
- Still the author's call: framing of the Viterbi result in intro/contributions, IIoT citation + licence,
  moving VII-G to the supplement, AI-disclosure responsibility sentence, Zenodo DOI, venue (suggested TMLCN).


### 2026-12-17: merged the author's `chatgpt/ieee-saturation-revision` into the paper
- Author asked to check "the latest paper" and merge it, keeping it professional and publishable. That branch
  (9 commits, forked from ee3b7554 like the second-review revision) adds `paper/ieee/secondary.py` (\sec macros,
  saturation_sweep.pdf with the frozen MLP) and a second, NumPy implementation in
  `supplementary/dfe_study/transfer/`: 20 paired fits (seeds 4101-4120; protocol b7631e1 before training),
  six frozen shifts, memory/time-varying taps (3620946), EPA/EVA/ETU x 5/70/300 Hz (a22f01a), continuous blind
  phase tracking (f54cd38) and refits on mobility data (5a51ba7).
- Review of that branch: all its text numbers match its CSVs; its scripts rerun here reproduce every CSV/TeX
  output byte-identically (figures differ only by Matplotlib font rendering; committed ones kept); it had no
  REGISTRY rows (now added). Its reference result: learned DFE < LS DFE in 20/20 runs, -9.1% (our E1: -7.0%,
  18/20 point estimates negative, 17 resolved, seed 154 resolved higher). Negated h1 and complex taps reverse
  the gain (consistent with our G2). Frozen receivers lose to differential detection under Doppler; tracking
  helps all nine cells; refits make the learned DFE best on EVA/ETU, tracked slicer best on EPA.
- Merge (main 15 pp, supplement 10 pp, clean build): our text is the base; their sections added as VII-E
  (transfer + G1-G4), VII-F (memory/mobility; figure moved to Supp. Fig. S7), VII-G (tracking/refit), plus
  Fig. 7 (sweep) and the 16-QAM wording. Superseded secondary items replaced by pre-specified ones (E1, Fig. 8,
  ablation, E2). Abstract rewritten (248 words). Fixed our wrong sentence "relay BER 0.00440 against at least
  0.01201 for every symbol-wise detector" (NL DFE exact taps is 0.01171). New macros \rbSeedRel, \rbSeedsNegPoint.
  check_numbers.py extended to the transfer outputs (rounding-aware for CSVs); provenance REGISTRY rows added.
- Still open: acknowledgment (both supervisors or Khina only); ViterbiNet, unequal hop SNR, CPU runtime.

### 2026-12-16, second round (second external review; review_checks_2 run; paper revised)
- Author pasted a second review (Major Revision, positive leaning, target TMLCN). It found a real error of
  ours: "one of three PC-MLP+FB networks is no better than the LS DFE" compared one network with the LS
  DFE's 3-seed MEAN; paired by seed all three are better (-0.00404, -0.00019, -0.00371). Fixed.
- `supplementary/dfe_study/review_checks_2.py`: protocol + self-check (exact reproduction of Part R/S rows)
  committed 58f57a51 BEFORE the run; results 856bcc5a; assets via `make_review2_assets.py` (\rb... macros,
  tab_review2_{tests,ablation,tail,ood}.tex, fig_review2_{seeds,tail}.pdf). All blocks new (seeds 10.0M,
  10.1M, 10.2M+). 15 tests, Holm: 14 supported, E2 not.
  * E1 (20 seeds, 1000 blocks): FB - LS = -0.00261 [-0.00350,-0.00171]; 17 seeds lower, 66/209 unresolved,
    seed 154 resolved HIGHER (+0.00092). LS spans 0.03642-0.03913, FB 0.03216-0.03891.
  * E2 TOST (delta 5e-4) FB(20) vs NL exact-tap blind: NOT equivalent; FB lower by 0.00043 [-0.00060,-0.00026]
    (NL DFE uses only the current sample; FB sees 5 future samples). E3 analytic vs fixed DFE: equivalent.
  * Ablation: blind phase compensation = 92% of the MLP-IQ->PC-MLP gain (-0.01184 of -0.01281); symbol
    target/diff. decoding (+0.00041) and removing biases (+0.00063) slightly worse; capacity -0.00201.
  * Part T (A=0.45, fixed eff. SNR, 1000 blocks): MLP mean 0.03269 < NL 0.03351 (S1), NL lower in 843/1000
    blocks (S2), CVaR10 0.07902 vs 0.10365 (S3), P(BER>0.1) 0.020 vs 0.044 (S4). A=0.7: NL lower mean.
  * Part G (unseen families, 500 blocks): no detector robust. Best family-trained: G1 FB 0.13177, G2 MLP-IQ
    0.11545 (negative tap reverses FB/DFE gains), G3 FB 0.04740, G4 (A=0.8) PC-MLP 0.06759.
- Paper (`paper/ieee/main.tex`, 12 pp; supplement 8 pp): reviewer's abstract adapted (244 words), 5 index
  terms, u_k full amplifier input, Prop. 1 assumptions, Corollary 1 (Walsh-Hadamard, odd terms only, cubic
  coeff 0.0040 for 4 taps at A=1.2; ref O'Donnell 2014), LS vs Adam, old vs new blocks, Table VIII table*
  with absolute BERs, new Fig. 6 (seeds), Fig. 7 (tail CDF/CCDF/scatter), Tables VI (ablation), IX (tail),
  X (OOD, table*), XI (tests E/S/G), Section VII-E unseen families, outlook, data availability with commits.
- Still open: acknowledgment (both supervisors or Khina only); ElevenLabs voice isolation; ViterbiNet,
  unequal hop SNR, CPU runtime not run.

### 2026-12-16 (IEEE paper rewritten after an external review; review checks run)
- Author pasted an external review (Hebrew): Major Revision, novelty risk; reframe as *when* learning helps
  (knowledge, mismatch, complexity); DFE central; analytic DFE threshold; relay-BER decomposition; PC-MLP
  controls; fixed effective SNR; related work (ViterbiNet, Meta-ViterbiNet, neural/Bayesian DFE); 12-13 pages.
- Review checks (`supplementary/dfe_study/review_checks.py`): protocol committed before the run (446435a2),
  results d7027cbf, assets 1529ffea (`make_review_assets.py` -> `paper/review_values.tex` \rv..., two tables,
  `fig_review_relay.pdf`). 1000 validation blocks at 10 dB: relay BER MLP-IQ 0.02976 vs fixed DFE 0.01577
  (x1.89); analytic DFE (Prop. 1, no data) 0.03817 = fixed 0.03832; PC-MLP 0.03889; PC-MLP+feedback 0.03474
  < LS DFE 0.03738 (T4 NOT supported, opposite direction; one seed of three is not better); oracle nonlinear
  DFE 0.03470, MLSE 0.02750, BCJR 0.02748, linear DFE with exact taps 0.10193. Fixed effective SNR 10 dB:
  retrained MLP beats fixed DFE at A=0.45/0.7 (T6/T7) and the nonlinear DFE at A=0.45 (T8 NOT supported,
  reverses the 50-block nominal-SNR ordering); A=0.7 unresolved (T9). At A=1.2 the fixed DFE is lowest.
- `paper/ieee/main.tex` rewritten: new title "When Does Learning Improve Two-Hop Relaying? The Role of Channel
  Knowledge, Model Mismatch, and Complexity"; abstract ~200 words; I-IX structure per review; Study T (thesis)
  vs Study D (re-implementation); tables: positioning, information per detector, composite (relay BER),
  tests T1-T9 (Holm), saturation (nominal vs effective). 10 pages. `paper/ieee/supplementary.tex` (8 pages)
  holds the moved thesis detail; xr-hyper cross-refs (S-/M-). check_numbers now checks both files.
- Not done (reported to author): OOD channel families, unequal hop SNR, ViterbiNet, CPU runtime; hybrid-DFE
  archive on chatgpt/hybrid-dfe incomplete, not used. Still open: acknowledgment (both supervisors or Khina
  only), ElevenLabs voice-isolation choice (key lacks audio_isolation permission).

### 2026-12-15 (IEEE paper back to the thesis structure, single author)
- Author: keep only their name; the ladder draft (eca445bd) read like a seminar, not a paper; stay close to
  the thesis and use figures from the talks. Done: `paper/ieee/main.tex` restored from the thesis-structured
  version (4cd57419) and extended from main's thesis: research questions O1/O2 and hypotheses H1-H5 (ch. 3),
  a 16-QAM branch with Table 4.x values (ch. 6: per-axis excess 0.0161-0.0174, joint 16-class level with DF
  0.03748 for five of six, Mamba-2 0.0121), "Hypotheses revisited" in the conclusion (ch. 8).
- Author block: Gil Zukerman only. Acknowledgment thanks Khina and Giryes, quoting the thesis front matter
  (V32 slide 1 names only Khina; flagged to the author).
- Talk figures kept: fig_chain (layer 3), fig_levels (layer-2 floor and the fixed composite; panel titles
  now "layer 2" / "fixed composite"), fig_pilot_sweep (Fig. layers34a). 15 pages, 0 overfull;
  check_numbers 420 numbers, 4 layout widths unmatched; provenance audit passes.

### 2026-12-15 (IEEE paper restructured along the defense/seminar ladder)
- Author: "use the later slides from the defense prep and the seminar". Paper now follows defense V32 and
  seminar v11 (private `relaynet2-defense-notes`): channel by channel, each saying what changed, what is tested
  and the strongest opponent. Sections V-VIII = channels 1-4 (flat known; fixed ISI; fixed composite; random
  composite). The DFE results sit inside channels 2 and 4 (dagger). Coded study = "channel 1, with a code".
  New tables: method x channel matrix (V32 s16), ladder (V32 s14), training data, who-leads summary (V32).
- New figures from `paper/ieee/make_figures.py` (asserts every quoted value; reruns byte-identically; writes
  `figures/figure_values.tex` macros \fv...): `fig_chain.pdf` (composite first hop stage by stage, from
  `supplementary/seminar/seminar_constellations.json`), `fig_levels.pdf` (channel-2 levels; Rapp squeeze of the
  channel-3 levels 41/22/12%), `fig_pilot_sweep.pdf` (all six pilot budgets with 95% intervals from
  `e6_partial_ported_results.npy`). The old `e6_partial_pilot_budget_sweep.png` copy was removed.
- Every V32/seminar number used was checked against main's chapters or committed data before use.
  16 pages, 0 overfull; `check_numbers.py` 406 numbers, 4 unmatched (layout widths); provenance audit passes.
- Correction to the entry below: V32 already uses main's numbers (L*=6.70, penalties 0.26-2.53 dB, 0.001354,
  1.20e-7, MLP leads CMA up to 12 dB, matched block DF). The flag "decks probably carry pre-17.10 numbers"
  was wrong; told the author.
- Open: authorship (V32 slide 1 names only Khina; seminar names Khina and Giryes; paper lists all three).

### 2026-12-15 (IEEE paper re-verified against main): thesis numbers now from origin/main d30bd82
- Author asked to make sure the paper uses the latest runs in relaynet2. Finding: the first draft quoted this
  branch's `thesis/chapters` (2026-09-03), but `origin/main` (d30bd82c, 2026-10-17; authoritative per
  CLAUDE.md; 362 commits not on this branch) changed many results and conclusions.
- Paper rewritten from main's chapters (now 14 pages, 0 overfull). Main changes carried over:
  block-normalized AF caveat (conventional AF 0.3418/0.2450/0.1437; MLP 0 dB margin 0.007); DF lower BER at 7 of
  11 SNRs (paired); Hybrid with a fixed 5 dB switch; Transformer ff 64; BPSK/AWGN training; min-size coded row
  18p w1; coded study on the matched metric (block DF leads everywhere, 30/30 trials); layer 2 MLP 0.0065 /
  1.456e-4 / 1.20e-7, genie Viterbi 0.001354, penalties 0.26/1.18/1.88/2.53 dB; layer 3 unresolved at 10 pilots;
  layer 4 lead over CMA only 0-12 dB; MMSE table values; Mamba2 QPSK >3.28; factorized-MLSE L* = 6.70 (joint
  3.35 only a diagnostic); memory table with CIs. Title drops "and Why".
- Figures copied byte-identical from main's `results/` into `paper/ieee/figures/` (blobs in the README);
  `refs.bib` is main's bib plus 8 entries. `check_numbers.py` now reads `git show origin/main:thesis/chapters/*`:
  397 numbers, 4 unmatched, all layout widths. `provenance_audit.py` passes on the branch and on main.
- DFE numbers unchanged: `supplementary/dfe_study` is still the latest complete DFE run (main lacks it;
  `chatgpt/hybrid-dfe` is a partial import marked "do not cite").
- 16 dB MLP cell: thesis and paper use 1.20e-7 (36 errors in 3e8 bits, codex_isi_fixed_budget_validation.json);
  main also has two 3e9-bit runs (1.48e-7, 1.43e-7) that its provenance ledger maps to the same cell. Within the
  descriptive interval; reported to the author, not changed.
- Not touched: the defense and seminar decks probably carry pre-17.10 numbers (e.g. "1-1.5 dB", L* 3.35, coded
  MLP advantage, "narrowly leads CMA"); flagged to the author only.

### 2026-12-15 (IEEE paper): journal version of the thesis, DFE as a marked added baseline
- Author asked "I want a thesis as ieee paper"; chose Journal (IEEEtran, two columns) and "Include DFE baseline".
- `paper/ieee/`: `main.tex` (12 pages), `refs.bib` (thesis bib + 8 added entries), `main.pdf`, `README.md`,
  `check_numbers.py`. Title "Learned Relays for Two-Hop Communication: Where Learning Helps, Where It Does Not,
  and Why"; authors Zukerman, Khina, Giryes (a proposal, not approved by the supervisors), TAU Faculty of
  Engineering, no e-mail addresses.
- Structure: system model, layer 1 (Tables 2 and 8, min-size table), coded block DF (Tables 34/37/38, Table 44
  ratios), layers 2-4 (E6, slicer floor, controls, MMSE and 3K sequence penalties, pilot sweep, blind), cost
  (L* = 3.35, latency and memory tables), Section VIII DFE (dagger-marked), discussion, conclusion.
- Thesis numbers are typed from `thesis/chapters/*.tex`; DFE numbers are `\input` from
  `supplementary/dfe_study/paper/` (paper_values.tex, values.tex, tab_*.tex, fig_*.pdf). DFE results stay in
  their own tables: that study retrained every detector, so they are not comparable with the thesis tables.
- `python paper/ieee/check_numbers.py`: 336 distinct numbers, 7 not verbatim in the sources, all explained in
  the README (4 layout widths, 0.0002 and 0.20 computed from tables, 120,000 from the DFE methods and script).
  `provenance_audit.py` passes. Nothing under `thesis/` or `results/` changed, so no thesis rebuild.
- Noticed, not changed: `thesis/main.tex` pdfauthor reads "Gil Zukerma"; the thesis gives the DF calibration
  worst case as 3.5% in Ch. 5 text and 3.6% in Ch. 1 and the Fig. 10 caption (the paper uses 3.6%, which is
  |0.0580-0.0560|/0.0560); the thesis's "7.2x at 20 dB" for coded vs uncoded DF reads 7.0x from the
  four-decimal table (the paper quotes the table values instead of a factor).

### 2026-12-15 (seminar v11 + Hebrew links): the two seminar corrections and the link in the Hebrew decks
- Author answered "כן" to: fix 3.76% -> 3.79% and "Gyris" -> "Giryes" in the seminar, and add the link to the
  Hebrew defense and Hebrew seminar too.
- Private repo 1361eac:
  - Seminar v11 (`seminar/tools/build_seminar_v11.py`, from the author's v10 at 79993df, which stays as committed):
    - slide 19 middle card "3.79% vs 46.1%" (DFE-LMS, 5 pilots, from the offline taps vs from zero; the build reads
      relaynet2 `supplementary/dfe_study/RelayNet_Composite_DFE_summary.csv`: Warm DFE-LMS 0.03787, Pilot DFE-LMS
      0.4605; the headline 3.76% is Blind warm DFE 0.03756 and stays). The author's edit had typed 6 over the 9.
    - slide 1 "Prof. Raja Giryes" (the author's ◘ separator kept);
    - slide 19 footer and the notes headers follow the backup's move to 21 (headers now 22, 23, backup 21);
    - the link on slides 1 and 23, and a Hebrew sentence about it before the thanks;
    - `RelayNet_Seminar_Hebrew_Script_v11.txt` written in v10's layout (the writer reproduces the v10 script exactly).
  - Seminar EN renamed v10 EN -> v11 EN (`build_seminar_v11_en.py`, `notes_seminar_v11_en.py`, deck, script, json,
    `slides_semv11en/`, `videos/seminar-v11-talk-20min-en.mp4`). Notes and narration identical to v10 EN; video
    rebuilt from cached audio (0 new takes), 20.0 min.
  - Defense V32 Hebrew: `defense/deck-tools/v32/link_v32.py` added the link on slides 1 and 37 and one sentence to
    slide 37's notes (in place; refuses a deck that already has the link). Script and notes PDF (99 pages) updated.
    `build_v32_en.py` now takes the link from V32; the rebuilt V32 EN is byte-identical to be00c05's in every part.
- Found, not changed: defense V32 slide 1 says "Supervisors: Dr. Anatoly Khina" only. "and Prof. Raja Giryes" was
  removed in the author's "update v29" (c50d710), carried into v31/v32; v30 and the seminar name both. Asked the author.
- Still open: "compress" wording in the seminar (slides 4, 11; notes 4, 10, 11), Hebrew backup notes untranslated,
  the V33 question.

### 2026-12-15 (link + seminar v10 EN): relaynet2 link on the English decks; English seminar from the author's latest v10
- Author: "Add also link to relaynet2 repo" + "for the seminar too, but from the latest version".
- Private repo be00c05 (+ db30ba3, a REVISIONS note):
  - `defense/deck-tools/repo_link.py`: "Code and data: github.com/Gilzuk/relaynet2" with a hyperlink;
    `without_link()` lets a build compare each slide with its source.
  - Defense V32 EN: the link on slides 1 and 37, one added sentence in slide 37's notes. Slides are
    otherwise byte-identical to V32. Video rebuilt as `defense-v32-talk-44min-en.mp4` (43.6 min; the
    43min file was renamed, not kept).
  - Seminar v10 EN, from the author's own update of v10 (975fefa, 79993df), not the v10 built here:
    - `seminar/RelayNet_Seminar_Composite_Distortions_v10_EN.pptx`, `RelayNet_Seminar_English_Script_v10.txt`;
      built by `seminar/tools/build_seminar_v10_en.py`, text in `notes_seminar_v10_en.py`.
    - The link on slides 1 and 23; slide 19's footer now points to backup slide 21 (its new position).
      Nothing else on the slides changed. "דחיסה" is translated "squeeze"/"saturation".
    - `defense/video/videos/seminar-v10-talk-20min-en.mp4`: 22 talk slides, 20.0 min, Google
      `en-US-Chirp3-HD-Charon`, chapters and English subtitles. 4 takes faster than 0.75 of the median
      pace all end in silence (measurement, not a listening test).
  - `make_videos.py`: "relaynet2" read as "relay net 2", "Giryes" sent as "Jiryes".
- Left as the author wrote them in the seminar (asked the author):
  - Slide 19 card "3.76% vs 46.1%" for DFE-LMS at 5 pilots; the data (0.03787) and the slide's notes say 3.79%.
    3.76% is the no-pilot DFE of the headline.
  - Slide 1 "Prof Raja Gyris" with a ◘ separator (was "Prof. Raja Giryes").
  - "compresses" (slide 4), "before compression" (slide 11 caption), "דחיסה" in notes 4, 10, 11.
  - The Hebrew notes headers still number 21, 22 and backup 23 after the backup moved to 21.
- The link points to relaynet2's root; the seminar and DFE code is on the feature branch until PR #191 merges.
- Hebrew V32 and Hebrew seminar have no link yet; the V33 question above is still open.

### 2026-12-15 (defense V32 EN): English notes and an English narration of the talk
- Author: "Translate to English and add narrote voice".
- Private repo 786c3f8 (merged with the author's commits in 143b1ce):
  - `defense/decks/RelayNet_Defense_v32_EN.pptx` and `RelayNet_V32_English_Script.txt`.
    - Built by `defense/deck-tools/v32/build_v32_en.py`; the English text is in `notes_v32_en.py`.
    - One English paragraph per Hebrew paragraph. The build asserts that every number of the Hebrew is in
      the English, except two the English spells out (slide 4 "two hops", slide 22 "ten to the minus").
    - Slides are byte-identical to V32. The 48 hidden backups keep their Hebrew notes (not translated yet).
    - 18 notes pages had `<a:endParaRPr>` before the runs (from V29 via V31/V32); moved in EN only.
  - `defense/video/videos/defense-v32-talk-43min-en.mp4`: 36 talk slides, 43.4 min.
    - Google `en-US-Chirp3-HD-Charon`, with chapters and English subtitles.
    - Not ElevenLabs: 20,710 credits were left, and the talk is 38,638 characters as sent.
    - `make_videos.py` gained English acronym rules and `--page-note`.
- Found while merging: the author's Dec 14 notes edits (9424977) went into v30 and v29, not V32.
  - In v30: wording on slides 3-6 and the time lines emptied.
  - In v29: an own outline as slide 2 notes. `RelayNet_Defense.pdf` there is exported from v30.
  - Neither V32 nor V32 EN has them. Asked the author whether to carry them into a V33 (Hebrew + English).

### 2026-12-14 (defense V32): the channel infographic, rebuilt, as slide 6
- Author: "where is the infographic slide".
  - The slide meant: seminar v6's slide 9, an AI image of the experiment's channel.
  - Seminar v7 had replaced it because of glitches.
  - V29 did not take it in any form.
- The author chose a native rebuild, placed after slide 5 "Echo. Squeeze. Spin. Noise.".
- Private repo, dcf9c1e: `defense/decks/RelayNet_Defense_v32.pptx`, with script and notes PDF.
  - Built by `defense/deck-tools/v32/build_v32.py` from V31.
  - Slide 6: the hop-1 chain, one panel per impairment, and one realization stage by stage.
  - All charts are native and read `supplementary/seminar/seminar_constellations.json`. It is
    illustration data, not BER.
  - Slides 1-37, 36 shown (15 is hidden), 51:00.
  - Agenda ranges, page numbers, headers and the named slide numbers are all moved.
- relaynet2 1b1e60c: two keys added to the constellation JSON, `after_rotation` and `noise_only`.
  - Earlier keys are unchanged.
  - REGISTRY consumer updated; the provenance audit passes.
### 2026-12-14 (defense V31): notes for the author's agenda slide
- Author: "the speaker notes that read the slide are missing".
- The slide meant: the author's update of V29 (private repo c50d710, merged in 8eda94f) added an agenda
  slide 2, "Where this talk goes", with no notes. It supersedes V30's contents slide, so V31 builds on
  the author's deck, not on V30.
- The same update also added a hidden copy of the training-settings backup as slide 14. It left the
  notes headers counting V29's 34 slides and emptied 16 planned-time lines.
- Private repo, 583d615: `defense/decks/RelayNet_Defense_v31.pptx`, with script and notes PDF.
  - Built by `defense/deck-tools/v31/build_v31.py` from the updated V29 plus V29 before the update
    (14f4a9f), whose time lines it restores.
  - Slide 2 notes read the slide: the ten sections, the four channels, where the DFE appears, the
    appendix. 1:15.
  - The talk is numbered by position, as the agenda slide and the author's page numbers already were:
    slides 1-36, 35 shown, "שקף NN מתוך 36". Planned 49:30.
  - Page numbers 15-35, 38-45 and 83 are set to position. The four named slide numbers point to their
    targets by title.
- `deck-tools/v26/make_notes_pdf.py` now heads talk pages by position. For contiguous talks the output
  is unchanged.
- Left as the author wrote them: slide 1's notes, including "שלום לכולם,." and a trailing "." line;
  "(Flat Rayliehg" in slide 4's notes. Hidden 37, 48-50 and 80 have no Hebrew notes.
### 2026-12-13 (defense V30): contents slide, on top of the author's V29
- Author: "a talk this long needs a table of contents slide".
- While this was being built, the author pushed their own V29 to the private repo (14f4a9f):
  - V28 with the seminar v10 picture slides, after Dr. Khina's Dec 13 dry run;
  - "compression" replaced by "saturation";
  - 34 talk slides, 48:15.
- My first contents slide, built on V28 under the same "v29" file names, was not pushed.
- Private repo, 772b948: `defense/decks/RelayNet_Defense_v30.pptx`, plus its script and notes PDF.
  - Built by `defense/deck-tools/v30/build_v30.py` from the author's V29.
  - New slide 2: the ten parts in three groups, each with its slide range. The ranges are read from
    the slides' section numbers.
  - 35 talk slides, 49:00.
  - V29 slide 9 "02 / PRIOR ART" sits between two "03" slides. In the contents it counts in part 03.
- Every slide number named in the deck is now set by its target's title. A backup's "ראו שקף 28"
  (V27 numbering) had been stale since V28; it now points to 45.
- `build_v28.py` now parses argv only under `__main__`. It still rebuilds V28 identically.
### 2026-12-13 (defense V28): the talk goes one channel at a time
- Asked by the author after Dr. Khina reviewed defense V27 and seminar v10: combine them, go channel by
  channel, say on each channel what is tested and how it compares with the previous one, and do not jump
  between methods. The author chose about 45 minutes, with the post-thesis DFE inside the channel it was
  measured on.
- Private repo, aaae13d:
  - `defense/decks/RelayNet_Defense_v28.pptx`: 29 talk slides of 73, planned 45:15 (V27: 43:30);
  - `RelayNet_V28_Hebrew_Script.txt` and `RelayNet_Defense_v28_Hebrew_Notes.pdf`;
  - built by `defense/deck-tools/v28/build_v28.py` from V27; Hebrew text in `notes_v28.py`.
- The ladder:
  1. flat Rayleigh;
  2. fixed ISI, taps [1, 0.7, 0.5];
  3. fixed composite, taps [1, 0.6, 0.4] (not the same taps as channel 2) + Rapp + random phase per block;
  4. random composite, taps redrawn per block, pilots 200 → 5 and then none.
  Thesis Table 6.1 has four layers too, but splits them differently (its layer 3 is the pilot budget).
- New slides: 10 (the ladder), 11 (method × channel matrix), 12/15/18/21 (channel headers: what changed,
  what is tested, contenders), 23 (no-pilot result, thesis Fig. 6.6), 25 (what the ladder shows).
- V27 slides 4, 5, 6, 9 and 14 are now hidden backups 31–35. V27 backups 28–65 are now 36–73.
- Every number on the new slides and in their notes is computed from committed data
  (`e6_*_ported_results.npy`, the DFE CSVs) or found in the thesis text; the build fails otherwise.
- The equal-budget and MMSE composite rows (Tables 6.6/6.7) are the size-sweep variant: BPSK, no phase.
  Slide 20 now says so.
- Fixed two stale slide numbers on V27 backups:
  - V27 64 said "slide 22" (now 17);
  - V27 55 said "Backup to slide 36", but V27 36 is the Hybrid backup; it now points to slide 26, the
    arithmetic slide.
- Not narrated. The V27 videos do not match V28.
### 2026-12-13 (narration V27): defense deck V27 narrated in Itamar's voice, backup slides included
- Author: "V27", then "Including backup slides" (all 65 slides).
- Private repo `defense/video/`: 2d2514b (first build), b43fe36 (author's spellings, rebuilt videos).
- New tools:
  - `notes_from_v27.py` → `notes_v27.json`. It asserts that the 26 talk slides read exactly
    `RelayNet_V27_Hebrew_Script.txt`.
  - `render_v27_slides.py` → `slides_v27/`. It makes static font instances and breaks the fi
    ligature in the render copy only.
  - `retake_truncated.py`.
- `make_videos.py` gained:
  - `--slides`, `--reuse-clips`;
  - `--unicode-math`, which reads Unicode formulas as Hebrew words and is off by default, so older
    narrations keep their cached text;
  - silent 5 s slides;
  - chapter names from each slide's own title.
- Slides 27, 30, 31, 32 and 62 have no Hebrew notes and are silent. No narration was invented for them.
- Checks:
  - `retake_check.py` covers ממסר/הספק, plus the author's words מקלט, מגבר, הגבר, מנחה: 142
    sentences, 0 flagged.
  - Cut-off takes (backup 59, backup 35 tanh line) were fixed; 0 left.
- The author's `RelayNet_V24_Hebrew_Script_Itamar_Pronunciation_Corrected.txt`, pushed mid-run, gave
  the spellings מַקְלֵט, מַגְבֵּר, הֶגְבֵּר, מַנְחֶה. Before it, מקלט was heard as "miklat" in 4 of 10 V27
  sentences.
  - One sentence uses הֶגְבֶּר (`_GAIN_FALLBACK`).
- Videos:
  - `videos/defense-v27-talk-36min-he.mp4`: 35.7 min. The script plans 43:30; the voice reads faster.
  - `videos/defense-v27-backup-63min-he.mp4`: 62.5 min.
- ElevenLabs: account 82,786 → 130,543 of 151,253 during the run; 20,710 left.
  - That window includes 17,843 credits of the parallel 32-slide recording below (109,250 → 127,093).
  - V27's own cost is about 29,914 credits for about 71,800 characters sent, about 0.42 per character.
### 2026-12-13 (defense recording, old pronunciation): 32-slide Hebrew talk recorded in session 014Yv7zV5v34WVf5pJKLswdQ
- Run from branch state a21bc23, before defense/ moved to relaynet2-defense-notes:
  `make_videos.py --backend elevenlabs --notes notes_talk.json --model eleven_v3 --voice l7Q9rbdCC6j3J5dNlOOg` (Itamar).
- Uses the rules from before the ממסר/הספק fix below: ממסר as "mimsar", הספק not vocalized.
- Result: 32/32 slides, 390 sentences, `defense-talk.mp4` 50.7 min, 53.0 MB, sent to the author.
  Ran in one pass with no failures or retries. ElevenLabs usage 109,250 → 127,093 / 151,253.
- The output is only in that session's container, in git-ignored `out-elevenlabs-talk/`, and is not committed.

### 2026-12-13 (narration): ממסר and הספק fixed in the 30-minute Itamar talk
- Author heard ממסר as "memser" and הספק as "safek".
- Listening test (`defense/video/pron_samples.py`, `pron_sample_relay_power.mp3`): option 1 for both.
  - ממסר keeps מֵמְסָר; the bad audio was particular eleven_v3 takes, mostly the plural "memserim".
  - הספק → הֶסְפֵּק in every form, with a vocalized prefix (`_POWER_FORMS`).
- New `defense/video/retake_check.py`:
  - reads cached takes as phonemes (wav2vec2-xlsr-53-espeak; needs torch and transformers);
  - re-takes the flagged ones and keeps the best take under the usual cache key.
- Two sentences said "memserim" 5 of 5 times and use the aleph plural מֵמְסַארִים (`_RELAY_PLURAL_FALLBACK`).
- `videos/seminar-talk-34min-he.mp4` rebuilt: 34.1 min, 68/68 sentences pass.
- Private repo bf5e472 (test ee970db).
- ElevenLabs 49,267 → 57,386 / 151,253.
- The author first asked to download the defense ("הורד" = download), then stopped it: "לא צריך את ההגנה".
  - The full defense re-take was killed part-way.
  - `videos/defense-talk-51min-he.mp4` keeps the old pronunciation.

### 2026-12-13 (seminar v10): DFE result and its SNR sweep moved into the talk
- User: "אז קודם כל הוסף את הבשורה הזאת וגם את השקף שמראה את הסריקה עבור עוצמות שונות".
  - "The sweep" was read as the DFE study's fixed-ISI SNR sweep (defense deck slide 22).
  - Not added: the thesis composite sweep (Fig. 6.4, `e6_composite_ported_results.npy`). It was offered as the alternative.
- Private repo 3e23e3c:
  - `seminar/RelayNet_Seminar_Composite_Distortions_v10.pptx`: 22 slides plus hidden 23.
  - `RelayNet_Seminar_Hebrew_Script_v10.txt`: 28:00, 2,012 words.
  - tools `*_v10.*`, plus `retime_v10_script.py`. It reproduces v9's header times exactly.
- New slide 19, the twist: MLP 5.27% → DFE 3.76% with the same offline prior. Cards:
  - 99.3% of 1,000 blocks for the fixed DFE (0.3, 0.2);
  - DFE-LMS at 5 pilots: 3.79% (warm start) vs 46.1% (cold start);
  - "≠ 4.86%": compare within the study.
- New slide 20: native log-axis chart (1e-6 to 1) of `RelayNet_DFE_summary.csv`.
  - Series: MLP-hard, DFE-LS, DFE-LMS; guide at 8 dB; zero-error points omitted.
  - Decade labels are slide text on a pinned plot area.
  - Panel, below 8 dB: MLP lower (4 dB: 6.49% vs 7.42%).
  - Panel, from 8 dB: DFE lower (12 dB: 4.4e-5 vs 1.4e-4); at 8 dB DFE-LMS overlaps.
  - Panel, composite: DFE lower in 6/6 tests at 5 dB and 5/6 at 0 dB.
  - Each statement is asserted on seed ranges in `finish_seminar_v10.py`.
- Scope slide (21) and closing slide (22) updated:
  - closing subtitle: "what you learn need not be a neural network";
  - closing card: DFE vs MLP.
- Backup renumbered to 23 and retitled.

### 2026-12-12 (seminar v9): hidden DFE backup slide added to the TED deck
- User: "הוסף והפקד לריפו", answering the open offer of a hidden backup slide on the DFE study.
- Private repo e37f6fd:
  - `seminar/RelayNet_Seminar_Composite_Distortions_v9.pptx` (20 slides + hidden 21);
  - `RelayNet_Seminar_Hebrew_Script_v9.txt` (backup appendix);
  - tools `*_v9.*` copied from v8 and extended.
- Slide 21 shows:
  - blind DFE 3.76% ± 0.27 vs the same study's MLP 5.27% ± 0.39;
  - warm DFE-LMS at 5 pilots: 3.79%;
  - cold-start DFE-LMS: 46.1% at 5 pilots, 5.37% at 200;
  - the fresh-draw check (0.3, 0.2): 3.83% vs 5.17%, 99.3% of 1,000 blocks;
  - limits: fixed ISI, MLP lower below 8 dB; 0 dB C4, retrained MLP lower.
- All of these are asserted in `finish_seminar_v9.py`.
- Slide 19 gets "(backup 21)" plus a bracketed notes cue. The timed talk is unchanged (28:00).

### 2026-12-12 (seminar v8): v7 retold in a TED-talk style
- User: "בסגנון TED talk". Interpreted as both the deck and the spoken script; v7 is kept as the plain version.
- Private repo a3fa2c9:
  - `seminar/RelayNet_Seminar_Composite_Distortions_v8.pptx` (20 slides, 28:00 of 30);
  - `RelayNet_Seminar_Hebrew_Script_v8.txt`.
- The script is the SOURCE of the notes. The pipeline is `prep_v8_notes.py` (script -> notes JSON; checks
  numbering and times, prints words per minute), then `build_seminar_v8.js`, then `finish_seminar_v8.py`
  (charts as v7).
- `finish_seminar_v8.py` also rejects any percentage on a slide or in the notes that is not derived from
  e6_partial_ported_results.npy.
- Arc: hook "Five known symbols" (2) -> problem (3-6) -> idea (7) -> question (8) -> experiment (9-16) ->
  reveal 12.35% -> 4.86% (17) -> chart "the order flips" (18) -> scope (19) -> takeaway "Few pilots? Trust what
  you learned. Enough pilots? Measure." (20).
- Colour code: teal = learned/MLP, orange = measured/pilots.
- All of v7's caveats are kept in the script. The DFE-study content is still not included (offered in the v7
  report; no answer yet).

### 2026-12-12 (seminar v7): the user's longer v6 deck, redrawn professionally
- User uploaded `RelayNet_Seminar_Composite_Distortions_v6.pptx`: 18 slides, now with an introduction and a conclusion.
  They said the graphics look poor and asked for a professional version. Kept: v6's content, order and Hebrew notes.
- relaynet2 471e537: `supplementary/seminar/seminar_constellation_data.py` -> `seminar_constellations.json`.
  - Seeded (2026), fixed taps [1, 0.5, 0.35] normalized, theta 0.65, 10 dB, saturation 1.2.
  - It replays `RandomISICompositeChannel` and asserts its stages equal the class output to 1e-12.
  - It is used for the four constellation panels (v7 slide 10) and the Rapp curve (slide 12). Illustration only,
    not a result.
  - REGISTRY row added; the audit is clean.
- Private repo 718a1b2:
  - `seminar/RelayNet_Seminar_Composite_Distortions_v6.pptx` (as uploaded);
  - `..._v7.pptx`;
  - `RelayNet_Seminar_Hebrew_Script_v7.txt` (18 sections, 28:00 of 30).
  - Built by `seminar/tools/`: `prep_v7_notes.py`, then `build_seminar_v7.js` (pptxgenjs; it is NOT preinstalled
    here, so run npm install pptxgenjs react react-dom react-icons sharp in a scratch dir and set NODE_PATH), then
    `finish_seminar_v7.py` (python-pptx: native charts, error bars as c:errBars, RTL notes), then
    `write_v7_script.py`.
  - Steps are in `seminar/REVISIONS.md`.
- Notes fixes:
  - v6 headers 10-16 sat on slides 11-17; they are renumbered.
  - Slide 9 has its own time.
  - BER is read in percent.
  - The 5-pilot gap is 7.48 pp (v6 said 7.49); v7 says "about 7.5".
- Not carried over: v6 dropped v2's DFE-study content. v7 follows v6, and adding it back is offered to the user.
- Gotchas:
  - LibreOffice skips a 2-point scatter series that is drawn first; put the curve first.
  - manualLayout on chart data labels renders differently in LibreOffice. v7 slide 16 has no on-plot labels; its
    values are in the verdict panel.

### 2026-12-12 (seminar v2): revised copy of the user's composite-distortions seminar deck
- User: "Yes" to the offer of a revised copy with review fixes 1-7, a hidden DFE backup slide and the script updated.
- relaynet2 0b7bdb4 and 924e79b: `supplementary/seminar/plot_seminar_pilot_sweep.py` -> `seminar_pilot_sweep.png`
  (slide 8; e6_partial_ported_results.npy; 95% intervals at all 4 plotted budgets, MLP band) and
  `plot_seminar_dfe_backup.py` -> `seminar_dfe_backup.png` (backup 11; RelayNet_Composite_DFE_summary.csv; same
  series as deck_slide23_composite.png, seminar style). Both assert the quoted values and rerun byte-identically;
  two REGISTRY rows; `supplementary/seminar/README.md`. Audit clean.
- Private repo e914fec: `seminar/RelayNet_Seminar_Composite_Distortions_v2.pptx` (10 slides + hidden 11) and
  `seminar/RelayNet_Seminar_Hebrew_Script_v2.txt`, built by `seminar/tools/build_seminar_v2.py` from v1 (unchanged);
  details in `seminar/REVISIONS.md`. Planned time 28:15 of 30 (v1 27:00): slides 7-10 rescaled by word count.
- Facts used on the slides: DFE study blind DFE 0.0376 vs its own MLP 0.0527 (not the thesis's 0.0486); warm DFE-LMS
  5 pilots 0.0379; the (0.3, 0.2) DFE is UNTRAINED (fixed feedforward 1/h0 and two feedback taps), 0.0383 vs 0.0517
  on 1,000 fresh blocks, lower in 99.3%.
- Note for future deck edits: v1 put formatting in a:pPr/a:defRPr with bare runs; v2 copies it onto each run.
  python-pptx's `_rel_ref_count` counts only r:id, not r:embed: do not use it to decide which image rels are unused.

### 2026-12-12 (deck v27): hidden backup 64 on the low-SNR check
- User: "V27 is with latest DFE trials" (answering the offer of a v27 backup slide on the 0/5 dB check).
- relaynet2 1802f9b: `supplementary/dfe_study/plot_deck_backup_low_snr.py` -> `deck_backup_low_snr.png` (8.3 x 4.95 in,
  backup picture frame), from `dfe_low_snr_summary.json` only: (a) composite mean BER at 0/5 dB, genie as hop-2 floor;
  (b) all pre-registered paired tests C1-C6 with 95% intervals. Byte-identical on rerun; REGISTRY row; README step 15.
- Private repo a9f63f8 (merged as b385eea): `defense/decks/RelayNet_Defense_v27.pptx` (26 visible / 65 total),
  `RelayNet_V27_Hebrew_Script.txt`, `RelayNet_Defense_v27_Hebrew_Notes.pdf` (77 pages, unchanged v26 make_notes_pdf.py),
  built by `defense/deck-tools/v27/build_v27.py`: backup 63's layout copied to new hidden slide 64; v26's 64 is now 65.
  Slide/notes numbers formatted from the JSON; outcomes asserted (5 dB: all six composite tests DFE lower; 0 dB: only C4
  MLP lower; C6 MLP lower at both; slide 22's fixed-ISI crossover at 8 dB from RelayNet_DFE_summary.csv). Every v26
  slide and its notes byte-identical; validator passes. Timed talk (26 sections, 43:30) unchanged.
- The private repo had a new commit from the user, e79b7fd (20:42): `seminar/RelayNet_Seminar_Composite_Distortions.pptx`
  and `seminar/RelayNet_Seminar_Hebrew_Script.txt`. Merged without conflict. Not reviewed yet: the seminar review given
  this session covered `relaynet2-thesis/seminar/Gil_Zukerman_Seminar.pptx` (Oct 18), not this deck.
  Then reviewed at the user's request (see progress.md); the revised copy was then made (seminar v2, above).
- Seminar review (relaynet2-thesis deck, no changes made): all numbers verified; main issues were missing DFE context
  on slides 6/10, notes filling the full 30 min, caveat-first takeaway lines, slide 9's title, caption-heavy table
  extracts, slide 8 legend collision, DejaVu Sans font.
- The progress.md ledger was NOT regenerated: this clone is shallow, so `--markdown` here mis-attributes old commits
  (e.g. f80ff22 for ac26dab). Regenerate from a full clone.

### 2026-12-12 (Overleaf sync fix): Gilzuk/relaynet2#191, open
- User approved the long-standing offer. Fix branch `claude/overleaf-sync-keep-published` off `origin/main` (d30bd82),
  commit e605672, PR https://github.com/Gilzuk/relaynet2/pull/191 into `main`. Not merged.
- Worse than the old caveat said: a FRESH clone adopts `relaynet2-thesis/main` then clears the tree, so a plain
  `make overleaf-repo` deleted seminar/ (2), submission/ (1), supplements/ (38) and the two README sections in a
  fast-forward push, no --force. Verified on the real mirror without pushing.
- Fix: `PRESERVED` folders carried over from the published head; README `## ` sections linking into them kept; published
  commits touching only them/README.md adopted by fast-forward (--no-renames). New script reproduces mirror 7a8dd86
  exactly ("already current", 93 files). 15 new tests (2 mutation checks), full suite 403 passed (venv Python).
- Docs on main: thesis/OVERLEAF_SYNC.md section, CLAUDE.md exception to "never edited directly", main's memory-bank.
- Worktree /home/user/relaynet2-main is that branch (not persistent).

### 2026-12-12 (DFE paper, low SNR): pre-registered check at 0 and 5 dB per hop
- User (Hebrew): add a check to the paper at 0 dB and 5 dB.
- `supplementary/dfe_study/dfe_low_snr.py`: protocol committed and pushed BEFORE the fresh run (4309725); results
  1d3f402. New seeds: Channel II blocks 9,000,000-9,000,999 (0 dB) and 9,100,000-9,100,999 (5 dB); Channel I test
  draws 9,200,000-9 and 9,300,000-9 (100k bits each, shared by seeds 11/22/33). Adds MLP-IQ and LS DFE retrained with
  all 12 training blocks at the test SNR, a genie relay (hop-2 floor) and relay BER. Self-check exact on every
  committed 10 dB composite row (DFE and MLP) and every 0 dB fixed-ISI row. A dry run on 20 ORIGINAL-seed blocks per
  SNR preceded the commit (disclosed in the docstring; protocol unchanged after it).
- Outcomes (decision rule: paired 95% CI excludes 0):
  - Channel II, 5 dB: all six C1-C5 favour the DFE (LS DFE 0.17832 vs MLP-IQ hard 0.21073; also vs MLP retrained at 5 dB).
  - Channel II, 0 dB: five of six favour the DFE; C4 reverses: MLP retrained at 0 dB beats the damped fixed DFE,
    +0.00604 [+0.00442, +0.00766] (DFE lower in 52.8% of blocks). Retrained LS DFE still beats retrained MLP (C3).
    Family LS DFE 0.38137 vs retrained MLP 0.38129: level (not pre-specified). Every relay unusable at 0 dB
    (relay BER 0.31-0.37, destination 0.36-0.41, genie floor 0.14645 = closed form). 20-sample phase costs ~0.014.
  - Channel I: MLP lower than DFE-LS/LMS at 0 and 5 dB (C6), consistent with the committed grid.
- Paper: new Sec. 5.5 + Tables 8-9 (assets 7d58fc0, `tab_low_snr*.tex`, `\pvLo...`), abstract/questions/findings/
  protocol/discussion/limitations/conclusion updated; relaynet2-thesis `claude/dfe-paper` e212789, 17 pages, no
  overfull boxes. Assets byte-reproducible; asserts every outcome the prose states.
- Audit: 13 unchanged paper outputs reproduced byte-identically after the additive script change, so they are in
  REVIEWED_STALE (849ca7d, same reason as mmse_equalizer.json). Audit clean.
- Merged into relaynet2-thesis `main` at the user's request (7a8dd86, --no-ff, pushed); README already points to it.

### 2026-12-12 (DFE paper): one self-contained paper, starting where the thesis ends
- User (Hebrew): the DFE extension paper did not stand on its own; mention the thesis only, and rewrite the paper
  with the thesis's end as its starting point.
- relaynet2-thesis branch `claude/dfe-paper` (b91f008, pushed, NOT merged to `main`): `supplements/dfe_paper/`
  `paper.tex` + `paper.pdf` (15 pages, pdflatex x2, no overfull boxes). Root README points to it first. The
  supplement and the validation note are unchanged.
- Starting point quoted from the OCTOBER 2026 thesis PDF (the mirror's `thesis.pdf`), whose wording and section
  numbers differ from this branch's `thesis/main.pdf` (still dated March 2026): Ch. 8 lists "decision-feedback
  equalization" among the "unmeasured alternatives"; Sec. 6.4.1 says "decision-feedback and reduced-state
  detectors were not evaluated"; the 1.8-2.3 dB MMSE lead there is the size sweep's best relay, not the 170-param MLP.
- Assets: `supplementary/dfe_study/make_paper_assets.py` -> `paper/` (5b8e5a5): 5 figures, 7 tables,
  `paper_values.tex` (\pv macros) + the validation note's `values.tex`/`fig_blocks.pdf` (its own code, byte-identical).
  Byte-reproducible; asserts the prose's orderings (ISI crossover 6/8 dB, cold-start tie at 200 pilots, nonlinear DFE
  beats retrained MLP at every A, order-aware DFE beats retrained MLP at L=5,7). Registered in the audit; audit clean.
- Observations the paper adds from the same data: on fixed ISI the MLP is better at <=6 dB, both DFEs from 8 dB
  (8 dB margin within the seed spread); at A=2.4 and A=inf the family midpoints beat the damped ratios.
- Merged into relaynet2-thesis `main` at the user's request (7a8dd86, --no-ff, pushed); README already points to it.

### 2026-12-12 (deck v26 notes PDF): slides with Hebrew presenter notes
- Private repo, 8178e34: `defense/decks/RelayNet_Defense_v26_Hebrew_Notes.pdf`, 76 A4 pages, right to left: cover, the
  26 talk slides (planned time as subheading), a divider, the 38 hidden backups. Each page: slide image, then notes.
- Built by `defense/deck-tools/v26/make_notes_pdf.py DECK.pptx OUT.pdf [WORK_DIR]` (LibreOffice renders an unhidden
  copy, pdftoppm -> JPEG, Chromium via Node Playwright prints). Rerun after any deck change; it is not automatic.
- Notes are the deck's own, Hebrew only, not reworded. Dropped: English sections, script header/closing lines, backup
  time lines (stale, from the 22-slide deck). LaTeX shown as plain text; display formulas kept after Hebrew lines.
- Backups 27, 30, 31, 32 have English-only notes and 62 has none: the PDF says "no Hebrew notes" for them.

### 2026-12-12 (deck v26): the fresh-draw check gets its own backup slide
- Private repo, 11082ec: `defense/decks/RelayNet_Defense_v26.pptx` (26 visible / 64 total) and
  `RelayNet_V26_Hebrew_Script.txt`, built from v25 by `defense/deck-tools/v26/build_v26.py`.
- New hidden backup 63, "Pre-registered recheck on new channel draws", placed after backup 62 in 62's layout.
  - Figure from `supplementary/dfe_study/plot_deck_backup_validation.py` -> `deck_backup_fresh_draw.png` (5f12845,
    registered in the audit, byte-reproducible).
  - Slide text and Hebrew notes numbers are formatted by the build script from the committed validation JSON/CSV.
  - The build asserts the claims it prints (993/1,000 blocks; matched MLP wins exactly at A = 0.45 and 0.7; every sign
    reproduced).
- Hebrew script: the same notes are appended after slide 26 as a Q&A appendix; the 26 timed sections (43:30) are
  unchanged.
- Every v25 slide is byte-identical in v26; v25 itself is unchanged; the OOXML validator passes for both.
- Gotcha: the deck's notes master has no body placeholder, so a notes page python-pptx creates has no text frame (why
  v25 could not annotate backup 62). `build_v26.py` copies slide 25's notes body shape; reuse that for any new slide.
- Backup page labels are incomplete (predates v26): B01-B35 skip slide 55; slides 55, 62 and 63 have none; slide 64
  (v25's 63) shows "62". Recorded in REVISIONS.md; not changed.

### 2026-12-12 (final): both DFE documents merged into relaynet2-thesis `main`
- With the author's approval, `claude/dfe-supplement` (702250b) and `claude/dfe-validation` (50bcd01) were merged
  with --no-ff into `Gilzuk/relaynet2-thesis` `main`, plus a README pointer (d97444b). The push was a fast-forward from
  1d78b86, with no force. Nothing outside `supplements/` changed except additions to the root README. The thesis
  (`main.tex`, `chapters/`, `thesis.pdf`) is untouched.
- Overleaf caveat: `scripts/overleaf_sync.py` (on relaynet2 `main`, not on this branch) regenerates that repo's
  tree from `thesis/` and deletes everything else. Its `--repo` push refuses while the remote has commits it lacks,
  and the seminar deck commits (988a567, 1d78b86) already block it. A `--force` sync would delete `seminar/`
  AND `supplements/`. Before any forced sync, either port them or teach the script to keep those folders.

### 2026-12-12 (latest): fresh-draw validation written up as a separate note
- The author asked for the validation "as a separated work": a standalone note, NOT an edit of the supplied supplement
  (which stays byte-identical to the author's ZIP on `relaynet2-thesis` branch `claude/dfe-supplement`).
- `Gilzuk/relaynet2-thesis` branch `claude/dfe-validation` (off `main`; 66ee22b, README fix 5f27b25):
  `supplements/dfe_validation/note.{tex,pdf}`, 8 pages, pdflatex x2, no overfull boxes. Touches nothing else;
  Merged to that repo's `main` later the same day (see above).
- Every figure, table and in-text number of the note comes from `supplementary/dfe_study/make_validation_note_assets.py`
  (066b4db) -> `validation_note/` (byte-reproducible; registered in `provenance_audit.py`); the note `\input`s
  byte-identical copies. Change a number only by rerunning that script and recopying.
- Facts the note states that were checked here, not assumed:
  - Push of e1d8b40 at 11:54:40 UTC, fresh run started 11:54:46, outputs written 11:55:35-11:56:19 (session log
    and file mtimes). The pre-registration is self-hosted (commit order), and the note says so.
  - The sweep's 21 settings are 18 distinct conditions (the reference sits on all four axes). The earlier
    "21 conditions" wording in this file and the report was loose.
  - Frozen MLP: the DFE is significantly lower in 17 of 18 conditions; the MLP is lower at A = 0.7, where the committed
    50-block interval had included zero. Matched MLP: the DFE is lower in 8 of 11, the MLP in 2 (A = 0.45, 0.7), and
    A = inf is inconclusive. At A = 2.4 (matched) the committed interval included zero and the fresh one does not.
  - 7 of 1,000 Part A blocks favour the MLP (no ties); the largest MLP advantage is +0.00079.
  - H2 excludes optimism above 0.00169 BER (4.4%) at 95%; smaller optimism cannot be ruled out.

### 2026-12-12 (later): DFE supplement source, deck figures, fresh-draw validation, deck v25
- Supplement LaTeX source arrived as `RelayNet_DFE_Thesis_Supplement_Source.zip` (SHA-256 d3e17026...121dcef5).
  The original handoff package with `SHA256SUMS.txt` was not attached, so no checksum was verified against it.
  - Committed to `Gilzuk/relaynet2-thesis` branch `claude/dfe-supplement` (413fee0) in `supplements/dfe_study/`;
    the earlier `supplementary_dfe/` copy (b1585eb) moved there. `supplement.tex` and the figures are byte-identical
    to the ZIP. Built with pdflatex (TeX Live 2023, apt) twice: 8 pages, text identical to the author's PDF.
  - The text is unchanged and still calls the damped ratios exploratory; §8 has a 69 pt overfull line. Both left as
    supplied. That repo's `main` and the submitted thesis are untouched.
- `supplementary/dfe_study/plot_deck_figures.py` (48a9f0c) rebuilds deck slides 22 and 23 from the committed CSVs;
  pixel sizes and every plotted point match the supplied PNGs. Registered in `provenance_audit.py`.
- `supplementary/dfe_study/validate_damped_dfe.py`: pre-registered fresh-draw test of (0.3, 0.2), ratios frozen.
  Committed and pushed BEFORE the run (e1d8b40); its self-check reproduces the committed rows exactly on the
  original seeds. Results committed in 48a9f0c (`validation_damped_dfe_*`), registered in the audit.
  - Composite, 1,000 new blocks (seeds 7,000,000+): DFE 0.0383 vs MLP-IQ hard 0.0517; paired difference -0.0133
    [-0.0139, -0.0128]; DFE lower in 99.3% of blocks. H1 and H3 (beats nominal 0.5/0.35) supported.
  - H2 no selection optimism: fresh minus exploratory -0.00003 [-0.0017, +0.0017].
  - The LS-trained blind DFE stays slightly better than the damped DFE (+0.00093 [+0.00065, +0.00122]).
  - Robustness sweep, 21 conditions x 200 new blocks (seeds 8,000,000+): every committed sign holds, including the
    strong-saturation conditions where the frozen or matched MLP beats the DFE.
- Deck v25 (private repo, eed3e1a; built by `defense/deck-tools/v25/build_v25.py` from v24 with asserted edits):
  - Every MLP multiplication count now names its network: coded-QPSK 22-8-4 is 208 per symbol (slide 20,
    backups 45-46), fixed-ISI 11-13-1 is 156 and composite I/Q 22-7-1 is 161 (slide 24).
  - Slides 22 and 23 use the rebuilt figures.
  - Hebrew notes for slides 20, 24 and 25, and the Hebrew script, are updated; backup 62 gets the fresh-draw line.
  - v24 is unchanged; REVISIONS.md has the v25 row.
- Ledger and `table_provenance.md` regenerated from a blobless full-history clone (764 commits; run the audit with
  `GIT_DIR=<clone>/.git GIT_WORK_TREE=<repo>`). One status moved: the E6 S1-S4 row reads "stale, reviewed" (the
  existing REVIEWED_STALE note covers 0a94217), not "ok"; the shallow clone had hidden that script change. Audit clean.
- Still open: no hardware latency measurements (counts are analytical); one channel family; v25 slide 62 notes
  not added (that notes page has no text frame); renders use substituted fonts (Aptos not installed).

### 2026-12-12: post-submission DFE study committed, provenance gap closed
- `supplementary/dfe_study/` (commit c5d8370) holds the experiments behind deck v24 slides 9, 22-24 and 26, hidden
  backup 62, and the standalone supplement `RelayNet_DFE_Thesis_Supplement.pdf`. None of it is in the thesis.
  The folder README has the run order, the rerun record and the remaining gaps.
- The supplement PDF is published on `Gilzuk/relaynet2-thesis` branch `claude/dfe-supplement` (b1585eb), in
  `supplementary_dfe/`. That repo's `main` (the Overleaf mirror) is untouched; merge only if the author wants it in Overleaf.
- The v24 Hebrew read-aloud script and a deck revision history (`defense/decks/REVISIONS.md`) are in the private repo
  (3987c2d).
- Origin: the author's handoff archive `RelayNet_Trials_and_Defense.zip`, written in a separate session.
  - Scripts and CSVs are committed byte-identical to the archive.
  - New `composite_paired.py` rebuilds the paired CSV, which had no generating script; its output is byte-identical.
- Independent rerun here: Python 3.13, numpy 2.5.3, scipy 1.18.1, numba 0.68.1, torch 2.15 CPU.
  - Fixed-ISI and no-training CSVs are byte-identical.
  - Composite: 1 bit in 2,968,500 differs (MLP-differential hard).
  - Robustness: 7 of 13,700 rows differ by 1 bit, all frozen-MLP rows.
  - No value quoted in the deck or the supplement moves. The 1-bit differences fit PyTorch float nondeterminism,
    not a model difference.
- Eight `DFE study:` rows added to `provenance_audit.py`; the audit is clean.
  - The ledger was regenerated later the same day from a full clone (see the section above).
- Open items at this point, all but one closed later the same day (see above): plotting script for slides 22-23,
  supplement LaTeX source, test-set choice of the damped ratios, and the unlabeled 208/156 MLP counts. Still open:
  slide 24's complexity numbers are analytical counts, not hardware timings.

### 2026-12-10: hidden-activation ablation (post-thesis) and defense deck v10
- New `hidden_activation_ablation.py` -> `results/hidden_activation_ablation.json` (registered in `provenance_audit.py`).
  Paired design: per seed, identical initial weights, training data and channel draws; only the HIDDEN activation
  changes, each chapter under its own protocol, 5 seeds. Needs PyTorch (installed CPU torch 2.15 in the container;
  without torch MinimalGenAIRelay silently falls back to NumPy SGD, which is NOT the thesis protocol).
  - Canonical (Ch. 5 MLP, 169 p., QPSK/Rayleigh): ReLU/tanh BER ratio 0.997-1.011 at every SNR and seed: no effect.
  - ISI -> AWGN (Ch. 6 MLP, 170 p.): tanh better from 4 dB up for every seed; ReLU/tanh median x1.30 at 8 dB,
    x2.36 at 12 dB, x3.48 at 14 dB (~0.8 dB at 1e-4); ReLU spreads more across seeds. Retuned ReLU not tried.
  - Post-thesis evidence only; nothing in the thesis rests on it.
- Earlier activation sweeps (`results/activation_comparison/`, `results/qam16_activation/`, March 2026) varied only the
  OUTPUT activation with ReLU hidden, at 6,000 bits/point; not in the thesis. Commit 4cc24a4's message claims the MLP's
  16-QAM floor fell 0.2202 -> 0.0630 with hardtanh; the committed data shows 0.1955 -> 0.1958 (no improvement).
- Tanh arm reproduces the committed E6 S1 data (~1e-4 at 12 dB vs 9.60e-5 in e6_sim_ported_results.npy). Thesis
  Table 6.3 prints 1.456e-4 for the MLP at 12 dB; its source was not found in this repo in a quick search (open).
- Defense deck v10 (private repo `relaynet2-defense-notes`, `defense/decks/RelayNet_Defense_v10.pptx`, 43 visible +
  13 hidden): new "Two channels, two problems" slide (10); hidden backups on DFE (analytic estimate, not in thesis),
  coded-study SNR/BER/mapping (no interleaver: diversity 3 not 5), multi-SNR training, and ReLU vs tanh; edits to
  slides 12, 37, 42 and the outline.
- Deck v11 (same repo): VAE slide 18's ELBO equation images were truncated at the right (second KL argument cut off);
  re-rendered in full, p/q defined on the slide, new hidden backup 57 "The ELBO term by term".
- Deck v12 (same repo, commit 34ab5ca; 58 slides, 44 visible): new visible slide 19 traces one 10 dB window through
  the VAE relay (encode q(z|y), sample, decode p(x|z), loss) and explains the ELBO for a reader who has not read the
  thesis; hidden backup 58 "The ELBO in plain words" replaces v11's backup 57. Numbers come from a VAE retrained with
  the thesis defaults (`defense/deck-tools/v12/vae_example.py`, `vae_latents_seeds.py`). These are labelled on the
  slide as an illustration, not thesis results. Finding: only 1 of 8 latents is active (avg KL 1.32-1.41, rest
  < 0.01; seeds 0-2), mean tracks the symbol (corr 0.99), sigma ~0.27. The thesis does not report latent usage.
- Deck v13 (same repo, commit f2161a0; 59 slides, 45 visible): new visible slide 5 "What goes wrong with the existing
  relays in practice" (AF noise amplification, deep-fade block gain, DF error propagation, ISI floor, CSI/pilots and
  MLSE cost, amplifier nonlinearity), each tied to a thesis section, with a chart of the thesis Rapp limiter at the
  composite channel's ISI levels (1.62/0.97/0.65 -> -41/-22/-12%; the 4th level is exactly 0; no 3-tap linear model
  fits the four outputs). All charts re-rendered at slide size from `main`'s committed data (no numbers changed),
  all diagrams and equation images redrawn whole (the equation PNGs had been cut off since v6); tools in
  `defense/deck-tools/v13/`. Gotcha: the deck's fonts (Public Sans, EB Garamond, Frank Ruhl Libre) are not installed
  in the container, so LibreOffice previews substitute them; check line lengths with margin.
- Supervisor rehearsal 2026-12-10 (Zoom cloud recording, read via the Zoom connector): transcript and a Hebrew summary
  mapped to v13 are in the private repo, `defense/notes/2026-12-10_khina_rehearsal/` (commit 8572dd3). Open items for
  v14:
  - Structure:
    - restructure "problem before solution": model, then AF/DF, then why it is hard, then RQ, then hypotheses;
    - focus on the ISI and composite story;
    - compress the architecture slides.
  - Definitions:
    - define SNR explicitly as the average per-hop Es/N0, with E|h|^2 = 1 and N0 = 10^(-SNR/10);
    - add a per-study table of what hop 1 and hop 2 are;
    - say why hop 2 is held fixed.
  - Wording: replace "capacity" (meaning model size) on slides 8, 14, 30 and 41.
  - New backups: larger constellations and training in a real system.
  - Unmeasured benchmark: LMS linear and DFE-LMS equalizers trained on the same training length as the MLP.
    Since run: the DFE study (2026-12-12 section) trains them on the MLP's labelled data.
  - Caution: the higher-order-modulation chapter is commented out of `thesis/main.tex`. In the thesis, 16-QAM appears
    only in the coded MCS grid.
- Deck v24 (2026-12-12): built in another session and uploaded here. Archived in the private repo as
  `defense/decks/RelayNet_Defense_v24_DFE_Complexity_Latency.pptx` (63 slides, 26 visible).
  - What it addresses: it restructures along the supervisor's comments.
  - New post-thesis results (slides 22-24, 62-63):
    - DFE-LMS (11 FFE + 2 FB taps) beats the retrained MLP on fixed ISI: at 12 dB, 4.37e-5 vs 1.73e-4, with 13 vs
      156 multiplications.
    - On the random composite channel at 10 dB, a family-trained DFE also beats the MLP.
  - Provenance gap closed 2026-12-12 (commit c5d8370): see the section above.

### 2026-12-08: all defense material moved to a private repo
- `defense/` is no longer tracked in relaynet2 (public); it is git-ignored and lives in private `Gilzuk/relaynet2-defense-notes`
  (same paths), together with the recorded talks (`defense/video/videos/`) and the author's v6 decks (`defense/decks/`).
  `DEFENSE_PRIVATE.md` (repo root) says how to restore it. Earlier relaynet2 commits still contain the folder.
- Teleprompter reverted to the deck's speaker notes (author's request) and republished; the page itself is still public.
- Audio cache (~350 MB) not kept anywhere durable.

### 2026-12-07 (later): pronunciation — ממסר back to Hebrew, thousands spelled out
- `make_videos.py`: ממסר → מֵמְסָר (plural מֵמְסָרִים, construct מֵמְסְרֵי; author picked tsere from 7 samples); supersedes ריליי.
  Comma numbers < 1,000,000 spelled out with niqqud (`he_number`): 3,000 = שְׁלוֹשֶׁת אָלָפִים (qamats under alef, author's pick),
  24,001 = עֶשְׂרִים וְאַרְבַּע אֶלֶף וְאֶחָד (counting forms above ten thousand, per author).
- 30-minute talk re-recorded with these: `out-elevenlabs-talk_30/defense-talk.mp4`, 34.2 min (77 sentences re-synthesized). ElevenLabs usage 36,093 / 151,253.
- Full version re-recorded too: `out-elevenlabs-talk/defense-talk.mp4`, 51.0 min. The 30-minute talk is for a seminar: its narration names no thesis chapter, table or equation numbers (commit 41e4d3c), re-recorded at 33.9 min. ElevenLabs usage 43,662 / 151,253.

### 2026-12-07: narration checked against the thesis; 30-minute talk re-recorded
- `defense/video/notes_talk_30.json` (condensed Hebrew, 20.8k chars) is the 30-minute talk; recorded to `out-elevenlabs-talk_30/defense-talk.mp4`, 34.0 min after the fixes (target 30; user offered further trimming).
- Narration audited against relaynet2-thesis 1d78b86; ten interpretive wordings fixed in all note files (commit 4568dd9): baselines causal "therefore" (Transformer sees full window and trails), training conclusion (Figs 9.3/9.4, not "generalization"), VAE beta interpretation removed, canonical/MLP regeneration as unisolated explanation, contribution wording (§6), H4 (Table 8.1 wording), coded 2,667 = better MLP read-out, ISI floor "approach 0.25", cost/delay belong to Ch. 6.
- Training-slide numbers (val error 0.1–0.3%, loss ×~12) come from `results/transformer_instability.json` (main, 2026-08-30), not the thesis text; narration attributes them to the training logs.
- Full 50-min Hebrew video (`out-elevenlabs-talk/`) NOT re-recorded with these fixes. English talk notes fixed; only the cover rendered (Google voice). Teleprompter notes.json and notes/notes_split.json synced; published teleprompter artifact not republished.
- Open: QUADRATOR pronunciation; ISI "what is tested" text on the slide itself.

### 2026-12-06 (later): ElevenLabs talk recorded, approved slide by slide
- Full talk: `defense/video/out-elevenlabs-talk/defense-talk.mp4`, 32 slides, 50.1 min, 51.9 MB (git-ignored; not in the repo). Model `eleven_v3`, voice l7Q9rbdCC6j3J5dNlOOg.
- Fixes made in `make_videos.py` (committed on this branch): every form of ממסר is read as the English word RELAY (ריליי, plural ריליז); שיושמו read as she-yu-smu (שׂ in the second ש); השערות with sin; "1 עד 4" said in words; list digits dropped in the question slide's groups, which is now one paragraph (`notes_talk.json` edited).
- Speaker notes: ISI slide (deck slide 22) gained a "what is tested" section in the uploaded v6 deck and in `defense/teleprompter/notes.json` (Hebrew and English). The slide itself is unchanged; a decision on a new slide or a layout change is pending.
- Not yet confirmed by the author: slides 2–32 pronunciation (slide 2 and 3 were re-rendered after the fixes).

### Pending (2026-12-06): ElevenLabs recording of the Hebrew defense talk — NOT STARTED

Task from the author: record `defense/video/notes_talk.json` (32 slides, title through `close`, no
Q&A/backup; ~36,900 characters as sent) with ElevenLabs. From `defense/video`:

```bash
python3 make_videos.py --backend elevenlabs --list-models        # free key check first
python3 make_videos.py --backend elevenlabs --notes notes_talk.json --model eleven_v3 --voice l7Q9rbdCC6j3J5dNlOOg
```

Voice `l7Q9rbdCC6j3J5dNlOOg` = "Itamar - Israeli Hebrew Narrator" (author-approved; if the API refuses it as
a library voice not in the account, add it to the account, do not switch voice). Pronunciation rules are
already in make_videos.py (plain Hebrew, ממסר vocalized "mimsar", English words in vocalized Hebrew letters,
"Early Stopping" → "תנאי עצירה מוקדם"); do not change them unless asked. Output: `out-elevenlabs-talk/`
(git-ignored). Sentences are cached in `cache/`, so a rerun never pays twice. Run in the background and report
progress; reply to the author in Hebrew.

Credits: Starter plan, ~30,250 left vs ~36,900 needed (eleven_v3, 1 credit/char), so the run is expected to
stop at ~80%. Then report slides recorded and credits still needed; after the author tops up, rerun the same
command. When all 32 slides are done, send `out-elevenlabs-talk/defense-talk.mp4` and record it here.
Never repeat a request to retry a charged failure; no paid tests beyond what is needed.

Status at handoff (session of 2026-12-06): the old key and a newly saved environment network secret
(`api.elevenlabs.io`, header `xi-api-key`, no prefix) both returned 401 "Invalid API key" from this session,
including a retry after >1 min. No paid request was sent, no credits spent, balance not yet read. The author
is opening a new session so the saved secret loads; if it is still 401 there, the key itself or a competing
secret for the same host in the environment's Network secrets is the likely cause.

### Latest (2026-12-03): narrated defense-slide videos (presentation material only)

New `defense/video/`: the oral-defense deck's 24 slides rendered to PNG, their Hebrew speaker
notes (`notes.json`), and `make_videos.py`, which narrates the notes with Google Cloud TTS
(he-IL) and builds per-slide clips, the full 20-slide talk and a backup reel (output in
git-ignored `out/`). Needs `GOOGLE_TTS_API_KEY` or a network secret for
texttospeech.googleapis.com. No thesis source, result or figure is touched; no PDF rebuild.

Later the same day: the deck gained 7 relay-architecture slides (31 in total; facts from
relaynet2-thesis 1d78b86 §4.2/Table 4.2), every deck and notes number was checked against that
thesis PDF, and the coded slide now shows the exact Table 5.4 values. Hebrew narration is
`--voice he-IL-Wavenet-B --style author`: full Dicta niqqud with term overrides, acronyms in
Hebrew letters, pace/pitch/pauses calibrated to the author's own reading (analyze_voice.py),
checked by Whisper (eval_diction.py: CER 5.4% vs 8.0% for the earlier Charon voice). English
narration stays en-US-Chirp3-HD-Charon. BER gaps are spoken in percent.

2026-12-04: the deck is now 38 slides. Added since: hyperparameter table (Table 4.2), data sets
and training runs, training data and recorded training results (results/transformer_instability.json),
two ViterbiNet slides (vnet-position after `question`, vnet-evidence after `verdicts`), a backup
slide of likely machine-learning questions (`b-ml`) and a references slide (`refs`, last: 22 of the
thesis's 52 entries, numbered as in its bibliography, titles checked against relaynet2-thesis
1d78b86). Their PNGs and notes are in `defense/video/`. **Narration is paused at the author's
request until they finish editing the deck**; the English video page still has the 31-slide
version. Before re-recording, read the live deck's slides for the author's edits first. The
author chose English narration only.

Same day: the `limits` slide gained a "Not tested" column (Hop-1-only training of the learned
relays, fixed destination, ViterbiNet/estimate-and-forward not run, BCJR control at the relay
output only, no train/test gap, cGAN not evaluated, no online adaptation; §2.2.4, §4.1.5, §6.2.3,
§7.1.4, §7.3–7.5), and the training slide now cites §9.2.2 for the per-epoch losses and original
checkpoints missing from the archive (it wrongly cited §7.1.4).

Defense Q&A fact: a train-vs-validation accuracy log does exist, outside the submitted thesis:
`results/all_relays_16class/training_log.json` (16-QAM, 2026-03-24, AWGN-era run; Mamba-2 16-class
train 91.56% vs val 80.13% at epoch 200, the others within ~1 point). The 16-QAM study was in
earlier thesis versions and was removed for page budget in 014ffd5 (2026-08-21, RERUN_CHANGELOG
"Scope reduction toward a 120-page budget"). Its table24 was re-measured on Rayleigh in d90cbbf
(2026-08-18) from cached weights; nothing in the repo ties the logged training runs to those
weights, and the log's own BER summary is the older AWGN evaluation. The slides' "no train/test
gap measured" stays correct for the submitted thesis.

Hebrew narration setting changed at the author's request (2026-12-04): first back to "option 5"
of the diction test (WaveNet-B), then the author chose version 3: `--voice he-IL-Wavenet-D --acronyms
hebrew` (full niqqud, normal pitch and pace, no SSML). The calibrated `--style author` sounded metallic
and is retired; the Hebrew page still has
the calibrated recording until the next recording run. Recording stays paused until the author
says they have finished editing; at that point record English (Charon) and Hebrew (option 5).

Recorded 2026-12-04 after the author said they had finished (the live deck had no edits of
theirs; all 38 slide files matched the last publish). English page CnDu3ckrKj9yFTY7sgYfrE v4 and
Hebrew page 6nM9jvrfzerJKSux1oYpeT v5 now hold 38 clips each. Talk (32 slides): English 24.4 min,
Hebrew 22.9 min; backup reel (6 slides): 3.4 / 3.7 min. Slide PNGs re-rendered in deck order
(single-slide renders had page number 1).

English narration rewritten as an English talk (2026-12-05), at the author's request ("recreated,
not translated from Hebrew"): `notes_en.json` and the deck's ENGLISH note blocks now hold the same
native-English text (3,903 words, down from 4,109; recorded: talk 24.2 min, backup 3.3 min, page v5); facts and numbers unchanged from the audited
notes, "If asked" cues kept in the deck only. Hebrew notes untouched. "מידע חלקי" now reads חֶלְקִי
via a phrase rule (PHRASES in make_videos.py).

Hebrew notes rewritten as natural spoken Hebrew (2026-12-05), author's request: professional terms
kept in English (author chose "E" for all 37 flagged terms; e.g. likelihoods, trellis, loss, batch,
fading, sequence models, error floor). `notes.json` and the deck's Hebrew note blocks match (3,240
words). The Hebrew voice says the English terms from Hebrew-letter spellings (`TERMS_HE` in
make_videos.py). Slide 2 now also shows the research question in Hebrew, worded as in
relaynet2-thesis `chapters/hebrew_abstract.tex` line 7; the deck gained the Frank Ruhl Libre face.
Recorded: Hebrew talk 26.7 min (was 22.9; the architecture-slide notes now carry the detail the
English ones had), backup 3.7 min, Hebrew page v7; English rebuilt for the new slide 2 (24.2 min),
English page v6.

Every slide now carries its main claim in Hebrew under the English title (author's request,
2026-12-05; terms in English as chosen). The cover uses the thesis's own Hebrew title (main.tex
line 446). Four architecture diagrams were shrunk about 4% and the VAE slide's right column
tightened so all 38 slides still clear the footer. Deck v42.

Author's wording pass on the Hebrew notes (2026-12-05, deck v43), wording only: "הנתונים (לא) תמכו
בהשערה X", "לא התקבלה הכרעה ברורה", ISI instead of "הד", and the author's listed phrasings for slides
2, 3, 16, 18, 19, 21-23, 28-31, 36. Numbers on every slide checked identical before/after. One request
not applied: restating H2 as "DF at least as good as every learned relay" would change the
hypothesis as posed (§3.3: lowest BER, outperforming all); the note states it as posed instead.
Hebrew claim lines on the slides are now right-aligned.
The live viewer scrambled mixed Hebrew/English claim lines (dir=rtl alone was not enough there), so
each line now carries explicit Unicode isolates (RLI..PDI around the line, LRI..PDI around each Latin
run) plus inline direction:rtl; checked in the real Slides viewer. Slide text switched to third person
at the author's request ("my relays", "MY READING", "my own next steps", "I make no...",
שלי/שמימשתי on the Hebrew lines). Speaker notes stay first person. Deck v44.

2026-12-05, deck v45–v47 (presentation material only; no thesis number touched):
- Equations on the 7 architecture slides, inside the WHAT IT DOES card, drawn as SVG text (MathJax
  install was blocked). AF/DF, MLP, VAE use the thesis numbering (Eqs. 2.3, 2.4, 2.8, 2.9, 2.11,
  2.12, 2.14, 4.8, 4.16). Hybrid uses §4.2. Transformer/Mamba-S6/Mamba-2 are tagged "code · §4.2"
  (attention per [27]) because §2.4 does not reproduce them. Code note: Mamba-2's Ā is diagonal per
  state dimension, while §2.4 describes SSD in general as scalar-identity.
- 139 links from every visible thesis reference (§, Table, Fig., Eq., Appendix, Ch.) to the exact
  page of thesis.pdf via jsDelivr, pinned to relaynet2-thesis 1d78b86.
- Hebrew speaker notes rewritten for oral-defense practice: continuous paragraphs, 15–155 words per
  slide, 4,190 in all. Additions are taken only from the slide or the thesis. No old number lost; every
  new number is on the slide. Four fidelity tightenings: slide 16 "ימתן", slide 18 "בטווח 0.004" and
  "נקודות אחוז", slide 19 "בשלושה מהערוצים". English sections and visible slides unchanged.
  Source: defense/pptx/he_defense.py. Practice text: defense/speaker_notes_he.md. Checks:
  defense/speaker_notes_validation.md.
- defense/RelayNet_Defense.pptx: image-faithful (1920×1080 renders), clickable link areas, notes with
  Hebrew paragraphs right-to-left and English left-to-right. Written with the standard library
  (defense/pptx/build_pptx.py) because npm installs are blocked here. Passes the ISO 29500 PML schema
  check and renders in LibreOffice.
- Not yet redone: the narrated videos still use the v44 images and the earlier narration (notes.json).
- Notes line breaks must be written as `<br>` inside `<aside>`. That is how the Slides editor itself
  saves them (`notes.replace(/\n/g,"<br>")`); its inline parser collapses literal newlines. With
  literal newlines every note became one right-to-left paragraph, with the English glued on and
  right-aligned. With `<br>`, the panel's textarea (dir=auto, unicode-bidi: plaintext) sets each line's
  direction: Hebrew right, English left. Checked in the real viewer. Deck v51 (all 38 slides). The
  author's own slide 3 line-break edit (v48–50) changed only whitespace, so it is superseded with no
  wording lost.
- Slide 15 (author's requests, v52–v53): final training loss in scientific notation, (1.8–2.3) × 10⁻³,
  2.56 × 10⁻², (2.1–2.4) × 10⁻³. "Held-out accuracy" became "Held-out error" = 1 − final_val_acc
  from results/transformer_instability.json: Transformer seeds 1–7 0.08%–0.29%, seed 0 0.29%,
  Mamba-S6 0.13%–0.24%. Footnote "does not match"; card "nearly the same held-out error". The notes
  now give both, error ~0.1–0.3% and accuracy 99.7–99.9%. Slide 37 (b-ml, Q2) still quotes held-out
  accuracy 99.7–99.9%, unchanged.
- Slide 2 (author's request, v54): the Hebrew research question now reads "שיושמו" (was "שמומשו"), and the
  notes say "שיושמו" (was "שמימשתי"). The word and "implemented" in the English quote are emphasized
  (bold, var(--orange)).
- Thesis links (v130): Safari ignores `thesis.pdf#page=N`; the viewer itself passes the full URL (it opens
  links with a temporary <a target=_blank>). All 139 links now open 4-page excerpts that start at the
  page: relaynet2-thesis branch claude/defense-pdf-excerpts, commit 020c04a, folder defense-excerpts/,
  pNNN.pdf = thesis pages NNN..NNN+3. Made with pdftocairo: pdfseparate output was 4 MB per file;
  pdftocairo gives 11 MB for all 54. Renders were checked against the thesis; the first-page text matches
  apart from the mapping of a few math glyphs. That branch must stay: the links pin its commit.
  A Claude-hosted viewer was not possible: artifact pages do not see their URL hash or query.
  The author edited 10 slides in the viewer after v54 (notes rewritten; arch-hybrid re-saved flat).
  The relink was applied on top of the live files, so nothing of the author's was lost.
- Deck v157: the author moved the ViterbiNet slide to after the d-memory divider; the editor saved it
  as `fa0b6cea` (no `vnet-position` file any more), so ISI is now slide 21. An editor save between v130
  and v157 dropped slide 21's whole <aside>; it was restored byte-for-byte from v130. After that, all
  38 slides had notes. Many notes are now the author's own rewrites (markdown-style). The repo's
  PowerPoint and practice text predate the reorder.
- v167: slide 21 Hebrew title line is now the author's: "ניצול ההקשר הזמני מבטל את רצפת השגיאות, אך פער
  הביצועים ביחס ל־MLSE נותר". Its notes are at the 4,000-character cap and end mid-sentence. The
  presenter speaker-notes window takes its direction from the Claude UI language (body dir=rtl), so
  English lines are right-aligned there; only the editor's notes textarea aligns per line.
- v188: slide 25 has two figures from the author's drawings, redrawn as SVG in the deck palette
  (defense/deck-tools/gen_cost_figs.py). In the left card, the crossover chart (2^(L+1) against 208,
  L* = log2 208 − 1 ≈ 6.70) replaces the big-number line. In the right column, the window-11 relay
  network (22 → 8 → 4, 176 + 32 = 208 MACs). Tables at 22px; all 38 slides still fit.
- v192: new slide `b-vnet-questions` ("ViterbiNet: likely examiner questions", 9 Q&As, from the author's
  image) inserted after slide 19 (d-memory divider), so it precedes the ViterbiNet slide (fa0b6cea, now 21).
  v195: its notes are a condensed bilingual version of the author's examiner Q&A (3,888 of the 4,000
  characters allowed); the full text is in defense/viterbinet_examiner_qa.md. Open point: slide fa0b6cea
  item 1 still says destination BER "equals the relay's own error rate only for hard-output relays".
  Per thesis §4.2 (Eq. hard-relay-composition, P_b = p1 + p2 − 2p1p2) it only increases with it;
  the author's own notes flag this as an error.
- v210: new slide `b-coded-questions` ("Matched metrics: likely examiner questions", 9 Q&As from the
  author's text on the coded-forwarding / matched-metric correction) inserted right after `coded`, so it is
  slide 28 of 40. Left card: the metric and the fix (Q1–4); right card: result and fairness (Q5–8); orange
  card: Q9 (coded Mamba not rerun). Footer links §5.5.1 (p068 excerpt) and Table 5.4 (p069). Notes: the
  author's Hebrew answers condensed, then English (3,061 of 4,000 characters), formulas wrapped in LRM.
  Every claim was checked against thesis §5.5.1 and agrees; "pp. 55–57" are printed page numbers (PDF
  68–70). Full text and check table: defense/coded_metric_examiner_qa.md. Builders:
  defense/deck-tools/coded_q_slide.py, coded_q_notes.py. The author's text suggested a hidden slide; it
  was added visible (hidden slides are skipped in presentation), and can be hidden on request. The
  page save between the read (version 1796484168-514f) and this publish touched only other slide files: deck.json was
  unchanged since it was read, and the server's slide files match the 40-slide order exactly.
- PowerPoint and practice text rebuilt from deck v210 (40 slides, 6 sections, 141 thesis links):
  defense/RelayNet_Defense.pptx, defense/speaker_notes_he.md, defense/pptx/{slides.json, links.json,
  build_pptx.py}. Notes are the deck's notes as they stand (mostly the author's own rewrites).
  build_pptx.py now renders the author's markdown-style notes: "### **x**" as a bold line, "**x**" as
  bold, "- " as a bullet. XSD-valid; notes pages checked in LibreOffice. Slides 7, 8 and 23 have notes
  at the 4,000-character cap; slide 23's end mid-word. defense/video/slides/*.png still hold the old
  38-slide renders (the video re-recording is on hold).
- ElevenLabs: defense/video/make_videos.py has `--backend elevenlabs` (plus --list-models, --list-voices,
  --model); cache files el-<hash>.wav, output out-elevenlabs/ / out-en-elevenlabs/. The key could not be
  saved from this session (request_credential refused: session too long); the author must add a network
  secret for api.elevenlabs.io, header xi-api-key, on the "Test" environment. Probe without a key returns
  401 (host reachable). Not yet run with a real voice; Hebrew model support to be checked with
  --list-models. notes.json / notes_en.json are still the 38-slide notes. Re-recording still awaits the
  author's go-ahead.
  Author's rule (2026-12-05): ElevenLabs Hebrew must use full niqqud on every word and English words in
  Hebrew pronunciation (no English accent). Enforced in make_videos.py (strict mode: --acronyms hebrew,
  VOC_HE, NAMES_VOC, vocalized one-letter prefixes) with a pre-synthesis diction check
  (--check-diction); the current notes.json passes with no leftovers.
- ElevenLabs via the claude.ai connector (2026-12-05): connected and loaded in this session (the API key in
  the "Test" environment still returned 401 here). First test: slide 2 (question), first three Hebrew
  lines with strict diction (510 chars, no leftovers), voice "Itamar - Israeli Hebrew Narrator"
  (l7Q9rbdCC6j3J5dNlOOg), model eleven_v3, 2 takes (26.1 s, 27.8 s), 1,020 credits. Flow
  wiv6prfQqNrEpLmpWUXc in the author's ElevenLabs account. Downloading the MP3s into the container was
  blocked by the session's safety classifier. Account: free tier, 10,000 credits/month, about 3,679 left.
  A full Hebrew narration of the current notes needs about 71k (slides 1-34) to 77k (all 40) credits per
  take (niqqud adds about 65%), so a paid plan; the author has not yet heard the test or approved more.
  The author then allowed the download: defense/video/out-elevenlabs/test/question-take{1,2}.mp3
  (git-ignored; 26.1 s and 27.9 s) were sent to them. Whisper medium: WER 0.185, CER 0.047 for both takes
  (earlier Google voices on a different passage: CER 0.067-0.08). "שיושמו" is heard as "שיוסמו", which is
  the correct sin pronunciation; take 1 "לתכנן" was heard as "לתחמן", take 2 "ביצעתי" as "מצאתי".
  Author's listening notes (2026-12-06): כל was read "kela" (qamatz qatan) and ניסוח as "nisuch"
  (furtive patach under final ח dropped). make_videos.py fix_vowels() in strict mode: qamatz qatan ->
  full holam (כּוֹל; 49 occurrences in notes.json), final ח with patach -> aleph+patach before the ח
  (נִסּוּאַח; 16 occurrences). Final ע with patach (18) left as is: not flagged, and Whisper heard
  שמופיע correctly. Re-test, same passage and voice (514 chars, 2 takes, 1,028 credits; about 2,650
  left): Whisper CER 0.007 / 0.013 (was 0.047), files question-v2-take{1,2}.mp3, sent to the author.
  Author (2026-12-06): stress matters (mil'el/milra): בפועל was "befoa-L" (should be be-FO-al) and
  ביצעתי "BE-tza-ti" (should be bee-TZA'-ti). Cause found: Dicta returns defective spelling, dropping
  the ו/י of the source word. make_videos.py to_male() (strict mode) restores the source letters around
  Dicta's vowels (137 distinct words in notes.json changed; 40 with doubled ו/י keep Dicta's form).
  Stress test (350 chars x 2 takes = 700 credits; about 1,950 left), stress-test-take{1,2}.mp3:
  version 1 full spelling + niqqud (new default), 2 unvocalized, 3 IPA (/beˈfoal/, /biˈtsati/), 4 niqqud
  with meteg on the stressed syllable. IPA is unreliable: take 1 skipped both IPA words entirely.
  Author's verdict: version 2 (unvocalized) of take 1 had the right stress. So make_videos.py now has
  --diction plain, the default for ElevenLabs Hebrew: Hebrew words as written, only the PRON ambiguous
  words vocalized, English terms still in vocalized Hebrew letters (no English accent), prefix vowels,
  fix_vowels on the vocalized parts; --diction full keeps the earlier all-niqqud mode. The diction check
  in plain mode only rejects Latin-letter words. Bug fixed: PRON entries מימוש, הגבר, ההגבר had been
  inside a comment and were never applied (both modes). Plain test of the slide-2 passage (309 chars x 2
  = 618 credits; about 1,330 left): question-plain-take{1,2}.mp3, Whisper CER 0.027 / 0.017 (full
  niqqud v2: 0.007 / 0.013); take 1 again "לתכנן" heard as "לתחמן". Sent; awaiting the author's ear.
  Author: ממסר read "mimeser" in plain text, should be "mimsar". make_videos.py NIQQUD_WORDS (pattern
  list; first entry ממס[רו]): matching words get Dicta's marks in full spelling inside plain diction.
  All 21 forms in the current notes (168 occurrences) come out right (מִמְסָר, הַמִּמְסָר, בְּמִמְסוּר ...).
  Check recording (slide-2 sentence 1 + "הממסר קולט..." from slide 3; 200 chars x 2 = 400 credits; about
  930 left): mimsar-take{1,2}.mp3, sent. Future misreads go into NIQQUD_WORDS.
  Author: both takes good, take 2 "more fluent and faster" (15.8 s vs 16.7 s). Then "do it on all words,
  not only the selected ones"; asked whether that meant niqqud on every word or Hebrew letters for every
  English word; no direct answer, so read as the latter (consistent with the plain-diction verdict) and
  told the author niqqud-on-all is one switch (--diction full). make_videos.py EN_HE (about 150 words)
  + LETTER_HE spelling + en_to_he(): all 158 English words left in the current 40-slide Hebrew notes
  (280 occurrences) now go out in Hebrew letters; LaTeX remnants read (|h₂|², \mathrm{} dropped);
  prefix vowels: ו before shva or ב/מ/פ -> וּ, ב/כ/ל before shva -> hiriq. Plain-mode size of the
  current notes: about 51k characters for all 40 slides, 47k for slides 1-34.
- Author asked again for Hebrew notes right-aligned and English left. The deck's presenter notes window
  still gives one direction to the whole note, so per the author's follow-up ("a file with English
  speaker notes and one in Hebrew") built defense/notes/speaker_notes_he.pdf (47 pp., RTL) and
  speaker_notes_en.pdf (41 pp., LTR): one page per slide with thumbnail, notes as in deck v210, markdown
  rendered, LaTeX rendered with KaTeX 0.16.9 (MathML; fetched to the scratchpad, not committed).
  Script defense/deck-tools/make_notes_pdfs.py; split in defense/notes/notes_split.json. Also two
  PowerPoint files with one language each (build_pptx.py now takes a 3rd arg, slides_he/en.json), sent
  to the author, not committed.
- Deck v211: slide 23 (baselines) notes had been cut mid-word by the 4,000-character cap ("...הנלמדו").
  The author's full text is not in the conversation history, so only the cut word was completed
  ("הנלמדות."); room made by removing the four blank lines directly under the section labels (no wording
  changed); now 3,998 characters. Any English key message that may have followed is lost. The PDFs now
  show each slide at full text width (1600-px pictures; he 60 pp., en 50 pp.); PowerPoint (combined and
  per-language), practice text and slides*.json rebuilt from v211.
- Deck v212: slide 4 (relays) notes said the MSE-trained relays were reused in the coding experiment
  without retraining. Wrong, as the author pointed out: thesis §5.5.1 trains a separate 756-parameter MLP
  (42->16->4, softmax) with cross-entropy on coded frames at 5/10/15 dB, and coded_mamba_relay.py trains
  the coded Mamba-S6 as a 4-class classifier with nn.CrossEntropyLoss (the thesis does not state the
  Mamba's loss; the code does). Ch. 4 (surrogates) says the learned relays use one of two losses. The
  Hebrew and English "coding experiment" paragraphs were rewritten accordingly (notes 3,977 characters).
  No other slide repeats the claim (slide 6 is about the canonical MLP; slide 28's "not retrained" is about
  the metric fix). PDFs (he 60, en 51 pp.), PowerPoint files and practice text rebuilt from v212.
- Author: the PowerPoint files cannot be edited (each slide is a picture). True by design: build_pptx.py
  places a full-slide render plus link hotspots. For an editable file the deck's own exporter is the right
  tool (export.js writes text boxes, native tables, RTL paragraphs and notes slides): download icon at the
  top right of the deck -> "PowerPoint, current fonts (.pptx)" or "PowerPoint, basic fonts (.pptx)".
  Offered to post-process that export into Hebrew-only / English-only notes if the author sends it.
- Author: "fonts missing" (PowerPoint export with current fonts). defense/fonts/ now holds the deck's four
  Google fonts as variable TTFs from github.com/google/fonts (EB Garamond, Frank Ruhl Libre, Public Sans,
  JetBrains Mono, with italics where they exist), their OFL licences and Hebrew install instructions
  (התקנה.txt); sent as deck-fonts.zip. Alternative without installing: export with basic fonts.
- Deck v215: author asked for standard PowerPoint fonts. All 319 font references (deck.css, inline styles,
  SVG text) mapped to basic faces: EB Garamond, Frank Ruhl Libre and the formula stack -> 'Times New
  Roman', serif (its Hebrew is Frank-Rühl style); Public Sans -> Arial; JetBrains Mono -> 'Courier New'.
  deck.json faces emptied (no Google Fonts). Slide 2's quote 64 -> 60 px to fit. Fit check: only slide 22
  (isi) overlaps the footer, unchanged from before (pre-existing). Checked in the real viewer. Notes PDFs
  re-rendered with the new fonts. defense/fonts/ is now only needed for older exports.
- Teleprompter (author: notes as a transparent overlay on the slide, so it looks like talking, not reading):
  plain-page artifact https://claude.ai/artifact/As42y5yxuE1G4qdMLnxZJ2, source in defense/teleprompter/
  (index.html, notes.json, slides/NN-<id>.jpg from the v215 renders, build.py rebuilds notes.json from
  defense/notes/notes_split.json). Slide full screen, notes in a see-through blurred band (top or bottom,
  glass/height/size adjustable), Hebrew RTL or English LTR, auto-scroll at a set speed, clicker/arrow keys;
  second tab in 'Audience view' shows the slide only and follows (BroadcastChannel + localStorage).
  The deck's own presenter window cannot be changed. After any notes change: rerun make_notes_pdfs.py,
  then build.py, then republish the page with the same files.
- Deck v216 (notes only, slides 11, 12, 38). Author asked (1) what stability metric was measured for Mamba and
  (2) whether checkpoints were chosen on training or validation loss and what the 15% hold-out does.
  (1) SNR penalty in dB against the reference (DF canonical, MLSE on ISI) at the BER targets the reference
  reaches (1e-1/1e-2/1e-3), largest over targets per seed; stability = best-to-worst range over 3 seeds,
  on the ~3K-parameter models (appendix 'Channel Models and Metrics of Chapter 6'). Canonical Mamba2-3K
  0.019 dB; QPSK ISI Mamba2-3K >3.28 dB historical (one seed missed 1e-3, bounded >+9.11) -> 0.973 dB in
  the rerun (sec 7.1.4). (2) Verified in checkpoints/checkpoint_{18,20,23}_*.py: weights kept on mean
  training-batch loss (improve > 1e-5, last kept restored), no validation loss computed, patience=0; the
  random 15% (7,495 of 49,968 windows) takes no gradient steps and only logs sign accuracy. Mamba-2 clips
  grad norm 1.0. seq_models_on_memory.py (sec 6.4.2) uses its own loop: final epoch, no hold-out, no clip.
  Matches thesis sec 4.3.3 on main. The '99.71% validation accuracy of the failed Transformer seed' is no
  longer in the thesis; not used. Notes PDFs rebuilt (he 60 pp, en 53 pp), teleprompter republished (v2).
- Deck v217: author asked for the hypotheses in the introduction, as slide 3, before the models. 'hypotheses'
  moved from 15 to 3 (after 'question'); slides 3-14 shift by one, 16+ unchanged. Its eyebrow was already
  '01 ·' and no note depends on its old place. Also fixed arch-mlp notes 'ראה שקף 19' -> 18 (the size slide,
  'Window length matters more than model size'; it had been off by one before the move). Slide PNGs
  re-rendered (rh/shoot_links.js; page numbers come from a CSS counter), notes PDFs and teleprompter slides
  rebuilt in the new order (teleprompter v3, old file names removed).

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

**Margins are already at the faculty minimum** and are not a lever. `main.tex`
sets `top=2.5cm, bottom=2cm, left=3cm, right=2cm`, which is TAU Faculty of
Engineering *Guidelines* A.3 exactly -- 3 cm binding side, 2 cm on the other
three, measured from the built PDF in commit `8610554`. Cutting further would
breach the format rule rather than exploit it, so the five pages have to come
out of content.
