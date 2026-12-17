# Test fixture

`studies.parquet` is a minimal 117-study subset of the gitignored IU X-Ray
tables (`data/processed/studies.parquet`). It exists only so the dataset
regression tests run in CI, where the full data is not available:

- 14 studies named by the labeler regression cases;
- all 52 template-report studies (`impression == "No active disease."`);
- the 51 studies sampled by `build_hand_check(..., seed=42)`.

It keeps the same seven columns and schema as the source table. Tests use the
full `data/processed/studies.parquet` when it exists locally and fall back to
this file otherwise. Regenerate from a machine that has the data:

```python
from pathlib import Path

import pandas as pd

from src.data.build_hand_check import build_hand_check

studies = pd.read_parquet("data/processed/studies.parquet")
required = {
    "CXR3707", "CXR3579", "CXR875", "CXR2550", "CXR3085", "CXR3170", "CXR179",
    "CXR420", "CXR1674", "CXR1608", "CXR2385", "CXR147", "CXR2401", "CXR3692",
}
tpl = studies[
    (studies["mesh_tags"].str.len() == 0)
    & (studies["impression"] == "No active disease.")
]
hc = build_hand_check(studies, seed=42)
ids = required | set(tpl["study_id"]) | set(hc["study_id"])
out = Path("tests/fixtures/studies.parquet")
out.parent.mkdir(parents=True, exist_ok=True)
studies[studies["study_id"].isin(ids)].reset_index(drop=True).to_parquet(
    out, index=False
)
```
