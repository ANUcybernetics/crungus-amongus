# crungus amongus

An archive of the [crungus](https://en.wikipedia.org/wiki/Crungus), the creature
that text-to-image models summon from a made-up word. It records the crungus
across Replicate's image models, from DALL·E mini (2022) onwards, and what
text-to-music and text-to-video models make of the same word. It's online at
[crungusamong.us](https://crungusamong.us).

Two components:

- **`pipeline/`**: a Python batch tool (`crungus`) that discovers models,
  generates images, sound and video clips, encodes them (AVIF; Opus with an AAC
  fallback; AV1 with an H.264 fallback and a poster frame), scores each image
  model's consistency with CLIP, projects an embedding atlas with UMAP,
  decomposes the images into eigencrungi in both pixel and CLIP space, renders
  the semantic axes with Kandinsky 2.2, reconstructs a curated handful of images
  as 3D meshes with Meshy, uploads to a Tigris bucket, and writes the data the
  site is built from
- **`site/`**: an Astro static site that presents the archive, per-model pages,
  the pan/zoom embedding atlas, the eigencrungi sliders, the sound archive, the
  video archive, the mesh viewer, and the display (a full-screen wall of images,
  or one at a time, for a gallery screen, with crungus radio shuffling every
  clip over it on `?radio`)

## Setup

```sh
mise install
(cd pipeline && uv sync)
(cd site && pnpm install)
```

The pipeline requires `REPLICATE_API_TOKEN`, `MESHY_API_KEY` for `mesh`, and
`CRUNGUS_S3_*` credentials for `sync` (all provided via the untracked mise
`[env]` block).

## Usage

### Pipeline

Stages are sequential, idempotent, and resumable:

```sh
cd pipeline
uv run crungus discover   # pin models from Replicate's image, music and video collections + data/curated-*models.toml
uv run crungus generate   # run predictions (spends money; see --dry-run, --modality, --max-predictions)
uv run crungus mesh       # images listed in data/mesh-queue.toml → Meshy GLBs (spends credits; see --dry-run)
uv run crungus optimize   # originals → AVIF + srcset thumbnails / Opus + AAC / compressed GLB; needs avifenc, ffmpeg, gltf-transform
uv run crungus analyze    # CLIP embeddings → consistency scores + atlas coords (images only)
uv run crungus sprite     # atlas sprite tiles for the site
uv run crungus eigen      # pixel-space PCA → eigencrungi sheet + coefficients (names: data/eigen-names.toml)
uv run crungus eigen --space clip  # CLIP-space PCA → semantic eigencrungi (embeds with ViT-bigG-14 first)
uv run crungus render     # decode the semantic axes' extremes with Kandinsky 2.2 (local GPU)
uv run crungus sync       # upload data/optimized/, data/derived/, data/thumbs/ and data/meshes/ to the public bucket
uv run crungus publish    # write site/src/data/models.json
uv run crungus status     # progress/spend summary
```

### Site

```sh
cd site
pnpm run dev
```

The build also emits a static JSON API, such as `/api/models.json` and
`/api/models/<slug>.json` (the routes are in `src/pages/api/`, and the shapes in
`src/lib/api.ts`). Entries link to the media in the bucket (they never embed it)
and to the item's permalink, an anchor on its model page
(`src/lib/permalink.ts`).

## Development

The checks for `pipeline/`:

```sh
uv run ruff check . && uv run ruff format --check . && uvx ty check && uv run pytest
```

and for `site/`:

```sh
pnpm run typecheck && pnpm run lint && pnpm run lint:css && pnpm run format:check && pnpm run test && pnpm run build
```

The site deploys to GitHub Pages on push to `main`. Corpus images are served
from the bucket at the pipeline's thumbnail widths (`src/lib/images.ts`), so the
build doesn't include the corpus. It fetches only the few link-preview images
that it turns into JPEGs.

## Licence

The code is [MIT](LICENSE) licensed. The licence doesn't cover the fonts in
`site/src/assets/fonts/`: Manrope is under the
[SIL Open Font License](site/src/assets/fonts/Manrope-OFL.txt), Adequate belongs
to [K-Type](https://www.k-type.com/licences/), and Archiv Grotesk is a trial
font from Plusminus Type.
