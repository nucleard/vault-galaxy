"""
vault_map_extract_3d.py  (v2 — tags as nodes)
Walks an Obsidian vault, extracts the link graph AND the tag graph,
embeds notes and tags via GloVe, lays everything out jointly in 3D with
UMAP, derives semantic colors via PCA, and writes vault_graph.js for
the vault-galaxy.html viewer.

Tags become first-class nodes: positioned semantically by their word
meaning, sized by usage count, connected by an edge to every note that
carries them. Tag positions are expanded about their own centroid
(TAG_SPREAD) so a tight cluster of flavor words stays readable.

Requires: gensim, umap-learn, scikit-learn, numpy
Run:      python vault_map_extract_3d.py
Output:   vault_graph.js  (place next to vault-galaxy.html)
"""

import colorsys
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

# --- Config ------------------------------------------------------
# Vault path: pass as the first command-line argument, e.g.
#   python vault_map_extract_3d.py "C:\path\to\your\vault"
# or edit the default below.
VAULT_PATH   = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\path\to\your\vault")
OUTPUT_FILE  = Path("vault_graph.js")
TITLE_WEIGHT = 3
TOP_BODY_WORDS = 40
MIN_WORD_LEN = 3
EXCLUDE_DIRS = {".obsidian", ".trash", "templates"}

# Tags
MIN_TAG_USES = 2                 # tags used fewer times than this are dropped
TAG_EXCLUDE  = {"todo", "inbox", "draft", "wip", "archive"}   # workflow noise
TAG_SPREAD   = 1.6               # radial expansion of the tag cluster about its centroid
TAG_MIN_DIST = 0.045             # relaxation: minimum spacing between any two tags
                                 # (fraction of layout size; a few iterations of push-apart)

UMAP_NEIGHBORS = 12
UMAP_MIN_DIST = 0.55       # raised from 0.3 — looser intra-cluster packing
UMAP_SPREAD   = 1.8        # companion scale; spreads the whole embedding
NODE_MIN_DIST = 0.02       # hard floor: no two nodes closer than this
                           # (fraction of layout size, enforced by relaxation)
# ------------------------------------------------------------------

WIKILINK = re.compile(r"\[\[([^\]\|#]+)")
TAG      = re.compile(r"(?:^|\s)#([\w/\-]+)")
TOKEN    = re.compile(r"[a-zA-Z]+")
HEXDECL  = re.compile(r"^hex:\s*[\"']?#?([0-9a-fA-F]{6})", re.MULTILINE)
STOP = set("""the and for with that this from your have are was were will would
could should about into over under after before between during just like very
not but you they them their there here when what which while been being its
also can may might must than then these those each other some more most all
any one two how out off does did doing has had""".split())


def tokenize(text):
    return [t.lower() for t in TOKEN.findall(text)
            if len(t) >= MIN_WORD_LEN and t.lower() not in STOP]


def tag_leaf(tag):
    """'flavor/stone-fruit' -> 'stone-fruit' (the leaf carries the meaning)."""
    return tag.split("/")[-1].lower()


def main():
    print("Loading GloVe (glove-wiki-gigaword-300)...")
    import gensim.downloader as gensim_api
    glove = gensim_api.load("glove-wiki-gigaword-300")

    print(f"Scanning vault: {VAULT_PATH}")
    notes = {}
    for md in VAULT_PATH.rglob("*.md"):
        rel = md.relative_to(VAULT_PATH)
        if any(part.lower() in EXCLUDE_DIRS for part in rel.parts[:-1]):
            continue
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        hexm = HEXDECL.search(text[:600])     # frontmatter lives at the top
        notes[md.stem.lower()] = {
            "id": md.stem,
            "folder": rel.parts[0] if len(rel.parts) > 1 else "(root)",
            "hex": hexm.group(1).lower() if hexm else None,
            "links": [l.strip() for l in WIKILINK.findall(text)],
            "tags": [tag_leaf(t) for t in TAG.findall(text)],
            "words": len(text.split()),
            "mtime": md.stat().st_mtime,
            "_title_tokens": tokenize(md.stem.replace("-", " ").replace("_", " ")),
            "_body_tokens": tokenize(text),
        }
    print(f"  {len(notes)} notes")

    # --- Note-to-note edges ---------------------------------------
    edges, inbound = [], Counter()
    for key, n in notes.items():
        for target in n["links"]:
            tkey = target.lower()
            if tkey in notes and tkey != key:
                edges.append([n["id"], notes[tkey]["id"]])
                inbound[tkey] += 1
    print(f"  {len(edges)} resolved note links")

    # --- Tags -------------------------------------------------------
    tag_uses = Counter()
    for n in notes.values():
        for t in set(n["tags"]):            # one edge per note per tag
            tag_uses[t] += 1
    kept_tags = sorted(t for t, c in tag_uses.items()
                       if c >= MIN_TAG_USES and t not in TAG_EXCLUDE)
    tag_edges = []
    for key, n in notes.items():
        for t in set(n["tags"]):
            if t in tag_uses and tag_uses[t] >= MIN_TAG_USES and t not in TAG_EXCLUDE:
                tag_edges.append([n["id"], "#" + t])
    print(f"  {len(kept_tags)} tags kept (>= {MIN_TAG_USES} uses), "
          f"{len(tag_edges)} note-tag edges")

    # --- Embeddings: notes ------------------------------------------
    print("Embedding notes...")
    note_keys = list(notes.keys())
    vecs = []
    for key in note_keys:
        n = notes[key]
        body = [w for w, _ in Counter(
            t for t in n["_body_tokens"] if t in glove.key_to_index
        ).most_common(TOP_BODY_WORDS)]
        title = [t for t in n["_title_tokens"] if t in glove.key_to_index]
        bag = title * TITLE_WEIGHT + body
        vecs.append(np.mean([glove[w] for w in bag], axis=0) if bag
                    else np.random.randn(glove.vector_size) * 0.01)

    # --- Embeddings: tags --------------------------------------------
    print("Embedding tags...")
    for t in kept_tags:
        toks = [w for w in tokenize(t.replace("-", " ")) if w in glove.key_to_index]
        vecs.append(np.mean([glove[w] for w in toks], axis=0) if toks
                    else np.random.randn(glove.vector_size) * 0.01)

    vecs = np.array(vecs, dtype=np.float32)
    n_notes, n_tags = len(note_keys), len(kept_tags)

    # --- Joint UMAP ----------------------------------------------------
    print("UMAP to 3D (notes + tags jointly)...")
    import umap
    pos = umap.UMAP(
        n_components=3,
        n_neighbors=min(UMAP_NEIGHBORS, max(2, len(vecs) - 1)),
        min_dist=UMAP_MIN_DIST,
        spread=UMAP_SPREAD,
        metric="cosine",
        random_state=42,
    ).fit_transform(vecs)
    pos -= pos.mean(axis=0)
    pos /= np.abs(pos).max()

    # --- Tag spacing -----------------------------------------------------
    if n_tags:
        tpos = pos[n_notes:]
        centroid = tpos.mean(axis=0)
        tpos = centroid + (tpos - centroid) * TAG_SPREAD     # radial expansion

        # relaxation: push apart any near-coincident tag pairs
        for _ in range(30):
            moved = False
            for i in range(n_tags):
                for j in range(i + 1, n_tags):
                    d = tpos[i] - tpos[j]
                    dist = np.linalg.norm(d)
                    if dist < TAG_MIN_DIST:
                        push = (d / (dist + 1e-9)) * (TAG_MIN_DIST - dist) * 0.5
                        tpos[i] += push
                        tpos[j] -= push
                        moved = True
            if not moved:
                break
        pos[n_notes:] = tpos
        pos /= np.abs(pos).max()        # renormalize jointly

    # --- Global relaxation: enforce a minimum distance between ALL nodes ---
    # Same push-apart idea as the tag pass, vectorized over every pair.
    # Preserves the semantic layout while guaranteeing individual nodes
    # stay resolvable instead of fusing into blobs.
    print("Relaxing node overlaps...")
    for it in range(60):
        diff = pos[:, None, :] - pos[None, :, :]          # (n, n, 3)
        dist = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist, np.inf)
        mask = dist < NODE_MIN_DIST
        if not mask.any():
            print(f"  settled after {it} iterations")
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            dirs = diff / dist[..., None]
        overlap = np.where(mask, (NODE_MIN_DIST - dist) * 0.5, 0.0)
        push = np.nan_to_num(dirs * overlap[..., None]).sum(axis=1)
        pos += push
    else:
        print("  reached iteration cap (some residual crowding may remain)")
    pos /= np.abs(pos).max()

    # --- Semantic color (PCA -> hue, notes + tags together) -------------
    print("Semantic color (PCA -> hue)...")
    from sklearn.decomposition import PCA
    p3 = PCA(n_components=3).fit_transform(vecs)
    hue = (np.arctan2(p3[:, 1], p3[:, 0]) / (2 * np.pi)) % 1.0
    c3 = (p3[:, 2] - p3[:, 2].min()) / (np.ptp(p3[:, 2]) + 1e-9)
    colors = []
    for h, l in zip(hue, c3):
        r, g, b = colorsys.hls_to_rgb(float(h), 0.58 + 0.14 * float(l), 0.75)
        colors.append("%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255)))

    def display_hex(hexstr):
        """Declared note color, lightness-floored for the additive renderer.
        Keeps the hue honest; lifts near-blacks so they glow instead of vanish."""
        r = int(hexstr[0:2], 16) / 255
        g = int(hexstr[2:4], 16) / 255
        b = int(hexstr[4:6], 16) / 255
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        l = max(l, 0.40)
        r, g, b = colorsys.hls_to_rgb(h, l, s)
        return "%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))

    for i, key in enumerate(note_keys):
        if notes[key]["hex"]:
            colors[i] = display_hex(notes[key]["hex"])

    # --- Emit --------------------------------------------------------------
    now = time.time()
    out_nodes = []
    for i, key in enumerate(note_keys):
        n = notes[key]
        out_nodes.append({
            "id": n["id"], "type": "note", "folder": n["folder"],
            "x": round(float(pos[i, 0]), 4),
            "y": round(float(pos[i, 1]), 4),
            "z": round(float(pos[i, 2]), 4),
            "c": colors[i],
            "in": inbound[key], "out": len(n["links"]),
            "words": n["words"],
            "age_days": round((now - n["mtime"]) / 86400, 1),
        })
    for j, t in enumerate(kept_tags):
        i = n_notes + j
        out_nodes.append({
            "id": "#" + t, "type": "tag", "folder": "(tag)",
            "x": round(float(pos[i, 0]), 4),
            "y": round(float(pos[i, 1]), 4),
            "z": round(float(pos[i, 2]), 4),
            "c": colors[i],
            "in": tag_uses[t], "out": 0,
            "words": 0, "age_days": 0,
        })

    payload = {"nodes": out_nodes, "edges": edges + tag_edges,
               "generated": time.strftime("%Y-%m-%d %H:%M")}
    OUTPUT_FILE.write_text(
        "const VAULT_DATA = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_FILE} ({len(out_nodes)} nodes, "
          f"{len(edges) + len(tag_edges)} edges)")


if __name__ == "__main__":
    main()
