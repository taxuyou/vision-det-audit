# Multi-Source Dataset Audit Report

| Metric | Value |
|---|---:|
| Rows total | 17 |
| Invalid geometry rows | 1 |
| Unique valid hashes | 12 |
| Kept clean rows | 9 |
| Same-class duplicates removed | 1 |
| Cross-class conflict groups quarantined (IoU >= 0.10) | 2 (4 rows) |
| Disjoint multi-label groups (review) | 1 |
| Active classes | 8 |

## Quarantined Cross-Class Conflict Pairs

| Label A | Label B | Quarantined Groups |
|---|---|---:|
| `cocoa` | `hot_chocolate` | 1 |
| `kimchi_soup` | `kimchi_stew` | 1 |

## Water-Filling Balanced Cap (`cap=5`)

- Total class assignments: **16 -> 16**

