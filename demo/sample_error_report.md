# Multi-Box Object Detection Error Report

| Images | Multi-Box Images | GT Instances | Box Recall (%) | Top-1 (%) | Top-3 (%) | Top-5 (%) | Class-Mean Top-1 (%) | Extra FP (>=0.30) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 4 | 19 | 94.74 | 47.37 | 89.47 | 89.47 | 50.00 | 1 |

## Breakdown by Source

| Source | Instances | Box Recall (%) | Top-1 (%) | Top-3 (%) | Suspects |
|---|---:|---:|---:|---:|---:|
| `src_a` | 10 | 100.00 | 80.00 | 100.00 | 0 |
| `src_b` | 5 | 100.00 | 0.00 | 80.00 | 1 |
| `src_c` | 4 | 75.00 | 25.00 | 75.00 | 0 |

## Mutual Confusion Clusters (Merge Candidates, `approved=false`)

| Canonical Proposal | Members | Instances | Own Top-1 Before (%) | Own Top-1 After (%) | Overall Gain (+pp) |
|---|---|---:|---:|---:|---:|
| `cocoa` | `cocoa`, `hot_chocolate` | 4 | 0.00 | 100.00 | +21.05 |
| `kimchi_stew` | `kimchi_stew`, `kimchi_soup` | 6 | 33.33 | 100.00 | +21.05 |
| **Total** | | | | | **+42.11** |

## High-Confidence Label Suspects (GT outside Top-5, Score >= Pred1 Mean)

| Image ID | Source | GT Label | Pred1 Label | Score | Pred1 Correct Mean |
|---|---|---|---|---:|---:|
| `s06` | `src_b` | `grilled_fish` | `iced_americano` | 0.950 | 0.890 |

