# Known-good builds and current work

## Known good

Tag `soak-good-20261219` -> commit `3a715ec`.

Validated by:
- A 6 h 17 m soak on 2026-12-19 (no device lost, no watchdog, VRAM flat around 3.6 GiB) on an RTX 2060.
- A 9 h+ run reported on a GTX 1650.

Caveat: the binary that soaked was built shortly before the binding-check fast path (a pure
early-out) was added; `3a715ec` includes it. No rendering behavior differs.

## Current work (on top of the tag)

FPS audit batches 1-3 (see `Fixes applied` notes in the audit vault): driver pipeline cache
persistence, RegDirty word mask, vertex format memo, checkpoint marker gating, batched guest
memory counters, stats atomics gating, draw pipe atomics, marker drain ordering, duplicate
test removal, present clear skip, host copy wait, CountUses ordering, batched GC downloads,
UnregisterImage swap-pop, FindTargetMemoized incremental hash, precise frame pacing, fault
log rate limit.

Open:
- Rare device losses: one dump from 2026-12-20 with no fault address. Suspect compute shader
  `42f2a521` (data-dependent loops, no shader patch), unproven - needs a marker-enabled soak.
- Stretched vertex geometry on a 4 GB GTX 1650 under VRAM pressure; precise readbacks did not
  fix it, and the write-fence launcher freezes that machine.
- The shader patch decision for `42f2a521`.
- Remaining large audit items: FindImage lock scope, protection outside region locks,
  recorder double-buffering on submit, present queue separation.
