# Release review

The uncertain model, label, loss and geometry implementations were removed and
replaced with local wrappers calling the external pinned dependency.
The unused legacy teacher adapter was deleted.
No DB source file is distributed. The external checkout is ignored.

Independent TR400/TD500 duplicate hashes and Tables 1–8 mapping are complete.
ICDAR2015 validation metrics and full/local consistency were rerun after the
upstream refactor. PG and TBG wrapper backward passes and upstream label/loss
imports were checked. No formal training was started.

ICDAR2015 training was verified in the original implementation. The refactored
upstream training path has not completed a full training run.
Total-Text/MSRA-TD500 training launchers and fresh environment installation have
not been tested. This limitation is disclosed rather than equated with the
historical training verification.
