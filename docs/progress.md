# Progress

- [x] T0 Recon — mapped existing scripts, index files, timestamps, and search output; found the design document at `docs/design.md`.
- [x] T1 Audio extraction — extracted 75 MP3 files (41.14 MB total); 0 failures, and `data/audio/` is untracked/ignored.
- [x] T2 Fixed clip-level split — 30 dev / 45 test clips (30 / 47 queries, all observed queries visual); regenerate only when new queries are added and before fusion numbers.
- [x] T3 Metrics — implemented moment/clip recall, temporal IoU, nDCG, and latency percentiles; 13 tests pass.
