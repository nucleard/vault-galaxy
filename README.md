# vault-galaxy

Render your Obsidian vault as a 3D galaxy — notes as glowing stars positioned
by **semantic similarity**, links as threads, tags as their own constellation.

![vault galaxy](docs/galaxy.png)

Unlike Obsidian's built-in graph view (force-directed: position = link
structure), vault-galaxy positions every note by what it **means**: each
note's content is embedded with GloVe word vectors and laid out in 3D with
UMAP. Notes about similar things become neighbors even if you never linked
them. The geography of the galaxy is the geography of your thinking.

## Features

- **Semantic 3D layout** — GloVe embeddings → UMAP, cosine metric
- **Tags as first-class stars** — positioned by their word's meaning, sized
  by usage, threaded to every note that carries them
- **Semantic color** — node color derived from a PCA of the embeddings, so
  hue carries meaning... unless a note declares its own:
- **`hex:` frontmatter override** — a note with `hex: "#c9614f"` in its
  frontmatter renders in that literal color (dark values are
  lightness-floored so they stay visible)
- **GPU rendering** — three.js point sprites, additive blending, UnrealBloom,
  a dust nebula that follows note density
- **Hover spotlight** — hover any star and its linked neighborhood ignites
- **Live tuning panel** — bloom, thread opacity, orbit speed, etc.
- **Built-in video capture** — records the canvas to a high-bitrate WebM
  (cursor-free by construction)

## Quickstart

Requires Python 3.10+ and Chrome/Edge.

```bash
pip install -r requirements.txt
python vault_map_extract_3d.py "/path/to/your/vault"
python -m http.server 8000
# open http://localhost:8000/vault-galaxy.html
```

The first run downloads the GloVe model (~370 MB, cached thereafter).
The extractor writes `vault_graph.js` next to the viewer; the viewer loads
it automatically (and falls back to demo data if it's absent, so you can
open the HTML before extracting anything).

Serving over `http://` is only needed for video capture; for plain viewing
you can simply open the HTML file directly.

## Controls

drag to orbit · scroll to dolly · hover a star for its info ·
**rec** button records a video · Esc stops recording

## Tuning

Extractor (top of `vault_map_extract_3d.py`):

| Constant | Default | Effect |
|---|---|---|
| `UMAP_NEIGHBORS` | 12 | lower = tighter local clusters, higher = more global structure |
| `UMAP_MIN_DIST` | 0.55 | intra-cluster packing looseness |
| `NODE_MIN_DIST` | 0.02 | hard floor between any two stars (relaxation pass) |
| `MIN_TAG_USES` | 2 | tags used fewer times are dropped |
| `TAG_SPREAD` | 1.6 | radial expansion of the tag constellation |
| `TITLE_WEIGHT` | 3 | how much note titles count vs body words |
| `EXCLUDE_DIRS` | — | folders to skip |

Viewer: the panel on the right edits the visual parameters live.

## Privacy note

`vault_graph.js` contains every note **title**, folder name, the full link
structure, word counts, and note ages — no body text. Treat it with the same
care as a table of contents of your vault. Sharing the viewer HTML alone
shares nothing (it falls back to demo data).

## How it works

1. Walk the vault, parse `[[wikilinks]]` (edges) and `#tags`
2. Embed each note: GloVe average of its title words (weighted) + most
   frequent body words; embed each tag by its leaf word
3. UMAP everything jointly to 3D; expand and relax the tag cluster; enforce
   a global minimum node distance
4. PCA the embeddings → hue, unless a `hex:` override is declared
5. three.js renders: one point cloud for notes/tags, one for dust, curved
   line segments for threads, UnrealBloom over everything

## Credits

Inspired by [Kat the Poet Engineer](https://x.com/poetengineer__)'s
embedding visualizations.

## License

MIT
