# Data

Place `train.csv` in this directory. It is not tracked by git.

Expected columns: `A1_Score` … `A10_Score` (0/1), `age`, `gender`, `ethnicity`,
`jaundice`, `austim`, `contry_of_res`, `used_app_before`, `result`, `age_desc`,
`relation`, and the target `Class/ASD` (0/1).

Obtain the file from its original source and check its licence before use.
Do not commit it to this repository. To use a different location:

```bash
export ASD_DATA_PATH=/path/to/train.csv
```
