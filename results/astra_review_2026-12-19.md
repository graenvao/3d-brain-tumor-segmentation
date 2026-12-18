# Astra review summary — 2026-12-19

Source conversation: https://chatgpt.com/c/6b259c8a-8620-83ee-b571-79bc3dac7c5e
(model GPT-6.3 Astra, discussed 2026-12-19; summary recorded by Jawirs)

## Verdict
Development prototype, not a validated segmentation result. Training used only
2 BraTS patients (367, 368); case 369 served both checkpoint selection and
reporting, so WT Dice 0.87 is an n=1 development score with selection bias.

## P0 implemented in this upgrade
- Explicit splits.json manifest, disjoint asserts, single-patient split fallback removed.
- scripts/metrics.py: WT/TC/ET Dice, HD95, precision/recall, volumes, documented empty policy.
- scripts/evaluate.py reproducible CLI bound to split manifest.
- Provenance sidecar (checkpoint+prediction SHA-256); app hides stale metrics,
  shows dynamic region Dice or "Not evaluated".
- Honest claim wording in app and READMEs; synthetic tests.

## Blockers / pending
- Independent evaluation on 20-30 held-out patients pending authorized BraTS data access.
- Tracked Git LFS objects include case 369 MRI + seg mask and checkpoint.
  BraTS terms restrict redistribution; history rewrite/removal needs owner decision.
  Public instructions no longer imply data is redistributed via this repo.
