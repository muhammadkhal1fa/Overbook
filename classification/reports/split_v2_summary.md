# Split v2 Summary

- Protocol: 85% development, 15% test, 10-fold group-aware CV
- Outer seed: `2026`
- Outer partition: `20` folds
- Test folds: `[17, 19]`
- CV seed: `2026`
- CV folds: `10`
- Drop columns: `ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges`
- Total rows: `79330`
- Total groups: `51893`
- Multi-row groups: `6024`
- Rows in multi-row groups: `33461`
- Largest group: `180` rows
- Mixed-label groups: `214`
- Overall positive rate: `41.73%`

## Outer split

| Split | Rows | Row % | Groups | Positive rate |
|---|---:|---:|---:|---:|
| development | 67433 | 85.00% | 44089 | 41.73% |
| test | 11897 | 15.00% | 7804 | 41.71% |

## Development CV folds

| Fold | Rows | % of development | Groups | Positive rate |
|---:|---:|---:|---:|---:|
| 0 | 6744 | 10.00% | 4422 | 41.73% |
| 1 | 6744 | 10.00% | 4426 | 41.73% |
| 2 | 6743 | 10.00% | 4292 | 41.73% |
| 3 | 6744 | 10.00% | 4419 | 41.73% |
| 4 | 6743 | 10.00% | 4428 | 41.73% |
| 5 | 6743 | 10.00% | 4402 | 41.73% |
| 6 | 6743 | 10.00% | 4421 | 41.73% |
| 7 | 6743 | 10.00% | 4427 | 41.73% |
| 8 | 6743 | 10.00% | 4424 | 41.73% |
| 9 | 6743 | 10.00% | 4428 | 41.73% |

## Validation

- Development / test group overlap: `0`
- Max outer splits per group: `1`
- Max CV folds per group: `1`
- Development CV fold values: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`
- Test CV fold values: `[-1]`

## Files

- Development: `C:\Users\PC\Desktop\ML classification\Overbook\classification\data\processed\split_v2\development.csv`
- Test: `C:\Users\PC\Desktop\ML classification\Overbook\classification\data\processed\split_v2\test.csv`
- Assignment SHA-256: `19a0725a66e48d0d4d76e009ce05ee4293ea51bad7cbc522b58b72ad95c30f40`

The development CSV contains `cv_fold` values 0-9. The test CSV uses `cv_fold = -1`. The test set is evaluated once after model selection, and thresholds are selected from out-of-fold predictions on the development set.
