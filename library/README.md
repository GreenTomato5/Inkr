# Data library

Everything you import into the annotator lives here, one folder per dataset.

## Import something
1. Put the data into `inbox/`. That can be either:
   - a folder holding one or more tifxyz meshes and their images, or
   - a `.twill` / `.trill` export.
2. In the annotator, open **File > Import data** (Ctrl+O). Pick the entry, check the name, the scroll and the scan, then click **Import**.
3. Click **Open dataset**. Each label you imported is now a box. Select one and press **V** to open it in the 3D label editor.

You can also browse to any folder from the same dialog; it does not have to be in the inbox. Or use the command line:
`python3 dataset.py import FOLDER [--name N] [--scroll S] [--volume URL] [--copy] [--serve]`.

## What a folder to import looks like
```
my_segment/
  my_segment.tifxyz/   x.tif y.tif z.tif meta.json   (the mesh; any folder holding x.tif, y.tif and z.tif)
  my_segment_ct.tif     CT of the surface (or a layers/ folder of slices; if missing, it is rendered from the scan, which is slow)
  my_segment_ink.png    ink prediction (optional)
  my_segment_inklabels.png    labels (optional): 255 or 1 = ink; or 0 / 128 / 255 = none / background / ink
  my_segment_mask.png   labelled area (optional): where the labels count; background = mask and not ink
```
- Files are recognised by their names (case does not matter): `ct`, `mean` or `composite` for CT; `ink`, `pred` or `prob` for ink; `inklabels` or `label` for labels; `mask` or `labelmask` for the mask.
- They can sit next to the mesh or in its parent folder. When several meshes share a folder, put each mesh's name in its file names.
- Images must be the mesh grid size times its pixels per node. A VC3D segment with scale 0.05 has 20 px per node.

## What a dataset folder holds
```
<dataset>/
  dataset.json      what was imported: from where, and which files were found
  meshes/<seg>/     the meshes (linked to the source, or copied with "copy into the library")
  strip/            viewer data built on import; rebuilt by a new import, so do not edit it
  annotations/      YOUR WORK
    events.jsonl    every edit you make (boxes, brush strokes, masks); the only file to back up
    labels3d/       3D labels computed per box
    exports/        .trill / .twill files from File > Export
```

Notes:
- A dataset with linked meshes needs its source folder to stay where it is. Tick "copy into the library" if the source might move.
- Re-importing under an existing name is refused once the dataset has annotations.
- Imported datasets appear in the scroll switch (top left) and in `../data/viewers.json`. Each one gets its own port, starting at 8830.
