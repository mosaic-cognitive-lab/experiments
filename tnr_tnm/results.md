# TNR / TNM experiment results

Deterministic reference models on seeded synthetic tasks. Seeds: 0, 1, 2, 3, 4. Task filter: `all`.

## At a glance

- TNR capacity recall: 2 slots=1.000, 4 slots=1.000, 8 slots=1.000, 16 slots=1.000 (overload 2x=0.500)
- TNR gating         : protected=1.000 vs ungated=0.000 (532 B for 4x32)
- TNM prediction     : accuracy=0.995 (min 0.992, max 1.000) vs uniform=0.0417
- TNM sparsity       : 21.6/576 entries, 173 B sparse vs 2304 B dense
- TNM forgetting     : initial accuracy=1.000, decay 0.75 vs 0.95 over 3 epochs

## TNR task 1: delayed recall capacity

| slots | dim | capacity accuracy | overload (2x) accuracy | footprint bytes |
|---:|---:|---:|---:|---:|
| 2 | 32 | 1.000 | 0.500 | 266 |
| 4 | 32 | 1.000 | 0.500 | 532 |
| 8 | 32 | 1.000 | 0.500 | 1064 |
| 16 | 32 | 1.000 | 0.500 | 2128 |

## TNR task 2: gated distractor writes

| write gate | target accuracy |
|---:|---:|
| 0.1 (protected) | 1.000 |
| 1.0 (ungated) | 0.000 |

Footprint: 532 bytes for 4 slots x 32 dims (float32 matrix + gates + occupancy).

## TNM task 1: sequence prediction

- vocab: 24
- train sequences: 32 x 24 tokens
- test sequences: 16 x 24 tokens
- accuracy: 0.995 (min 0.992, max 1.000)
- uniform baseline: 0.0417
- sparse entries: 21.6 of 576 possible (density 0.037)
- logical footprint: 173 bytes sparse vs 2304 bytes dense

## TNM task 2: forgetting curve

Vocab 16, 3 training epochs, initial accuracy 1.000. Decay applied with prune threshold 0.03.

| decay | step | retained mass | entries | accuracy |
|---:|---:|---:|---:|---:|
| 0.75 | 0 | 1.0000 | 16.0 | 1.000 |
| 0.75 | 5 | 0.2373 | 16.0 | 1.000 |
| 0.75 | 10 | 0.0563 | 16.0 | 1.000 |
| 0.75 | 20 | 0.0000 | 0.0 | 0.000 |
| 0.75 | 30 | 0.0000 | 0.0 | 0.000 |
| 0.95 | 0 | 1.0000 | 16.0 | 1.000 |
| 0.95 | 5 | 0.7738 | 16.0 | 1.000 |
| 0.95 | 10 | 0.5987 | 16.0 | 1.000 |
| 0.95 | 20 | 0.3585 | 16.0 | 1.000 |
| 0.95 | 30 | 0.2146 | 16.0 | 1.000 |

## Scope limit

These are small reference models for Phase 2B (gated slot matrix + sparse transition memory), not trained neural networks or TinyML. Logical footprint excludes Python interpreter/dict overhead; TNR counts numpy array bytes and TNM counts 4-byte token id + 4-byte float weight per sparse entry.
