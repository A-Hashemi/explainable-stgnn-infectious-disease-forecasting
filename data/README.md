# Data directory

Place the following files in this directory before running the experiments:

| File | Purpose |
|---|---|
| `Table_1_static_deso_level_features_2020_.csv` | Static DeSO-level demographic and socioeconomic features |
| `Table_2_dynamic_daily_deso_level_features_2020_.csv` | Daily DeSO-level epidemiological and syndromic features |
| `deso_nodes.csv` | Node index to DeSO identifier mapping |
| `edge_index.npy` | Graph connectivity array with shape `[2, E]` |
| `DeSO_2025_fixed.geojson` | DeSO polygon geometries used for mapping and graph construction |

The model scripts resolve this folder relative to the repository location, so they can be run from any working directory.

## Access

The underlying study data combine publicly available epidemiological information with restricted Swedish national-register and SWECOV data. Access to restricted data must follow the approvals and data-use procedures described in the associated manuscript.
