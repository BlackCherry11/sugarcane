# Contributing to Lumora

---

## Workflow

1. Branch from `dev`, not `main` (create `dev` first if it doesn't exist yet)
2. Name branches: `feature/your-feature` or `fix/your-fix`
3. One experiment or pipeline stage per notebook where possible
4. Update `Progress.md` after any meaningful milestone
5. Open a PR into `dev` when ready (even solo, this keeps history clean)

---

## Adding a Notebook or Script

- Reusable logic goes in `scripts/`, not buried in a notebook
- Exploratory/one-off work stays in `notebooks/`
- Save any quantitative results to `results/` as a `.json` file
- Update `Progress.md`

---

## Environment Changes

### Update the environment
```bash
conda env update -f environment.dev.yml --prune
```

### Export the lockfile after any change
```bash
conda env export --no-builds > environment.lock.dev.yml
```

### Commit both files together
```bash
git add environment.dev.yml environment.lock.dev.yml
git commit -m "chore: update environment dependencies"
```

---

## Google Earth Engine Setup

### Project config
Scripts read your GEE project ID from `config.py`, which is gitignored (each
person's project ID stays local, never committed).

1. Copy the template: `cp config.example.py config.py`
2. Open `config.py` and set `GEE_PROJECT_ID` to your own GEE project ID
3. Never commit `config.py`

### Syncing exported scenes from Drive
GEE exports (`batch_export.py`) land in a `Lumora` folder in Google Drive, not
locally. We use `rclone` to sync them down to `data/raw/`.

**One-time setup:**
```bash
brew install rclone
rclone config
```
Follow the prompts: new remote → name it `gdrive` → storage type `drive` →
leave client_id/secret blank → scope `1` (full access) → auto config `y`
(authorizes via browser) → not a team drive.

**Every time you export new scenes:**
```bash
rclone copy gdrive:Lumora data/raw/ --include "S2_*.tif" -P
```

---

## Commit Convention

Every commit message follows this format:

type: short description in present tense

| Type | When to use |
|------|-------------|
| `feat` | Adding something new (pipeline stage, model, script) |
| `fix` | Fixing something broken |
| `docs` | README, CONTRIBUTING, Progress.md |
| `results` | Logging experiment/validation outcomes |
| `refactor` | Restructuring code, no behavior change |
| `chore` | Environment, .gitignore, tooling, data folder setup |

---

## Platform Notes

### Mac (Apple Silicon)
Conda environment: `hsi`, Python 3.11. Run scripts from the terminal with
`conda activate hsi` rather than an IDE's Run button, to avoid interpreter
mismatches.

### CRS Reminders
- AOI shapefiles: EPSG:4326 (WGS84 lat/lon)
- Downloaded Sentinel-2 scenes: EPSG:32737 (UTM Zone 37S) — reproject anything
  before combining layers that don't match.

