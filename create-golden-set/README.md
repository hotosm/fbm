# create-golden-set

The editor for the golden validation set of the HOT building dataset: a React app, hosted as the static Hugging Face
Space [LundAISociety/golden-set](https://huggingface.co/spaces/LundAISociety/golden-set). Reviewers sign in with
Hugging Face, take a batch of 10 tiles, correct their labels against the imagery and the model's buildings, and commit
the batch. The Python side (picking the tiles, baking them, pulling the reviews, exporting a version) is `src/golden`;
see the main README.

## Where the data is

| What | Where |
| --- | --- |
| The queue: the tiles in the order they are picked (fixed; never regenerate it once reviewing has started) | `outputs/golden_set_drone/queue.jsonl` (gitignored) |
| What the editor shows of each baked tile, before the upload | `outputs/golden_set_drone/hub/` |
| The baked tiles, `state.json` (who holds which batch) and the reviews (`reviews/<batch>.json`) | private dataset repo [LundAISociety/hot-golden-set](https://huggingface.co/datasets/LundAISociety/hot-golden-set) |
| The reviews pulled down, one GeoJSON per tile, and a log | `outputs/golden_set_drone/labels/*.geojson`, `outputs/golden_set_drone/reviews.jsonl` |
| A dataset version with the accepted tiles as validation | `outputs/v<version>/` |
| The first, all-projects set (archived) | `outputs/golden_set/` |

`src/golden/hub.py` describes the hub repo's layout. The editor reads and commits to `LundAISociety/hot-golden-set`;
set `VITE_GOLDEN_REPO=<owner>/<name>` to point it at another repo (e.g. a throwaway copy for testing).

## Workflow

```bash
uv run golden-set sample                     # once: the queue (refuses to overwrite it without --force)
uv run golden-set bake --tiles 400 --n 200   # bake the first 400 tiles of the queue and upload them to the hub repo
# ... reviewers work in the Space ...
uv run golden-set pull                       # the committed reviews -> outputs/golden_set_drone/labels/
uv run golden-set export --version 1 --base hub:LundAISociety/hot-building-segmentation@v0.0
```

## Running the editor

Needs Node and pnpm (`corepack enable`).

```bash
cd create-golden-set
pnpm install
pnpm dev          # http://localhost:5173; asks once for an HF access token that can write the hub repo
pnpm test         # vitest
pnpm lint && pnpm typecheck
```

Locally there is no OAuth: the token is kept in the browser's localStorage; reload to be asked again. On the Space,
sign-in goes through Hugging Face OAuth (configured in `space/README.md`) and the token must be granted to the
LundAISociety org.

## Deploying

```bash
pnpm run deploy                                                   # build to dist/ and add the Space's README
hf upload LundAISociety/golden-set dist . --repo-type space       # publish
```

## Code

- `src/core`: tile types, geometry, matching labels to the model's buildings (`match.ts`), drone imagery
- `src/state`: sign-in (`auth.ts`), the hub repo — taking batches and committing reviews (`hub.ts`), the editor's
  store (`editor.ts`), loading the next tiles ahead (`preload.ts`)
- `src/editor`: the canvas, toolbar and sidebar
