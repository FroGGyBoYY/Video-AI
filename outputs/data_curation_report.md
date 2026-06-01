# Data Curation Report

## Summary
- Train examples: 22
- Validation examples: 5
- Train manifest: `data/manifests/train_curated.jsonl`
- Validation manifest: `data/manifests/val_curated.jsonl`
- Average original caption chars: 850.4
- Average curated caption chars: 68.3
- Max original caption chars: 13179
- Max curated caption chars: 165

## Tags
- long_original: 1
- manual_override: 13
- prefer_title: 1

## Sample Curated Captions

| Split | ID | Original Chars | Curated Caption | Tags |
|---|---:|---:|---|---|
| train | `train_00001` | 697 | red kites feeding near a lake at a visitor centre in Wales | manual_override |
| train | `train_00002` | 171 | Sheep with lambs, a horse with foal and cows running in the field for the first time after the winter | - |
| train | `train_00003` | 413 | carriages and buses moving around Place de la Concorde from a moving automobile | manual_override |
| train | `train_00004` | 161 | With coach and horses through a German town | - |
| train | `train_00006` | 100 | Thoroughbred racehorse, Nyquist, in the starting gate before the running of the 2016 Kentucky Derby | - |
| train | `train_00007` | 460 | horse riders in a national cross country race jumping over outdoor obstacles | manual_override |
| train | `train_00008` | 204 | Horses ( Equus ferus caballus ) running and following one animal that is demonstrating leadership, being positioned at the top of the dominance hierarchy in the herd | - |
| train | `train_00009` | 4633 | archival film footage of a rural homeplace scene | manual_override |
| train | `train_00011` | 12 | moon over Joshua Tree National Park at night | manual_override |
| train | `train_00012` | 35 | waterfall flowing through Krka National Park | manual_override |
| train | `train_00013` | 75 | Squirrel in Dubrava Ščomyslickaja natural monument | - |
| train | `train_00014` | 89 | speaker in a National Park Week video | manual_override |

## Notes
- Original captions and source attribution are preserved in each item's `curation.original_caption` and `source` fields.
- This is a heuristic pass for cheap smoke training, not a final human-quality captioning system.
