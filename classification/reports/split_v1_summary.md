# Split v1 Summary

- Seed: `42`
- Fold partition: `20` folds
- Drop columns: `ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges`
- Total rows: `79330`
- Total groups: `51893`
- Multi-row groups: `6024`
- Rows in multi-row groups: `33461`
- Largest group: `180` rows
- Mixed-label groups: `214`
- Overall positive rate: `41.73%`

| Split | Rows | Row % | Groups | Positive rate |
|---|---:|---:|---:|---:|
| train | 55534 | 70.00% | 36287 | 41.73% |
| validation | 11897 | 15.00% | 7809 | 41.72% |
| test | 11899 | 15.00% | 7797 | 41.73% |

## Group overlap

- Train / validation: `0`
- Train / test: `0`
- Validation / test: `0`

- Assignment SHA-256: `677454903daca54244b3c2f0b6f84db8c42a67bc5cf25d2a59e5749924828213`

Assignments and group tables are generated under `classification/artifacts/splits/` and kept out of Git.
