# Data

This folder holds no committed data. Everything here is generated.

## `raw/`

`ai4i2020.csv` is downloaded from the official UCI archive:

- URL: https://archive.ics.uci.edu/dataset/601/ai4i
- DOI: 10.24432/C5HS5C
- License: CC BY 4.0
- Downloaded: 2026-11-28
- SHA-256: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`
- Size: 10,000 rows × 14 columns, 522,048 bytes

To obtain it:

```bash
python -m src.data_loader
```

The loader downloads the published zip, extracts `ai4i2020.csv` and verifies the
checksum. It refuses to continue if the extracted file does not match, which protects
against a changed or partial download.

The raw file is never edited. All cleaning or corruption happens in memory or in
`data/processed/`.

## `processed/`

`split_indices.npz` stores the single stratified train/test split as row positions:

| Key | Contents |
|---|---|
| `train` | 8,000 row positions |
| `test` | 2,000 row positions |

Storing positions rather than a copy of the data means the split stays valid if the raw
file is downloaded again, and makes it impossible for two experiments to drift onto
different rows without it being visible. Delete this file and rerun any notebook to
regenerate an identical split (`random_state = 42`).

Both folders are gitignored except for the `.gitkeep` placeholders, so no dataset is
redistributed from this repository.
