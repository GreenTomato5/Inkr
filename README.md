# inkr

Label ink on unrolled papyrus scroll surfaces, in 2D and in 3D.

inkr shows each scroll winding as one long flattened image (CT and an ink prediction), side by side. With it you can:
- box letters, name them, and mark what is ink and what is not;
- turn those labels into 3D ink labels in the scan's voxel grid;
- paint corrections directly in 3D.

It runs as a desktop app (Windows, macOS, Linux) or as a local web server.

## Features
- **Strip viewer:** every winding of a scroll side by side, with CT and ink overlay, contrast controls, a minimap, and a z cross-section panel with each winding's ring.
- **Boxes and letters:** box a letter (B), mark it complete, partial or no-ink, and set its ink cutoff. Right-click > *Name the letter* (F2, with a Greek palette; `?` marks an uncertain reading).
- **3D label editor (V):** each labelled pixel becomes a column along the surface normal, running from the back face of the sheet to the void. A brush paints ink, non-ink or erase on it, and *Recalculate* updates the label.
- **Exports:** `.trill` (3D voxels plus the 2D view) and `.twill` (2D labels on the flattened images). Both are plain zip files with everything needed to rebuild training tifs: `python3 trillwill.py to-tifs FILE OUT`.
- **Data library:**
  - *File > Import data* turns a folder of tifxyz meshes plus CT, ink and label images (or a `.twill` / `.trill`) into a dataset.
  - *File > Open folder* opens an existing strip or dataset folder in place.
  - Every edit is appended to `annotations/events.jsonl`, the only file to back up.
- **Safe by design:** edits are fsync'd before the server answers, undo replays the log exactly, and one annotation folder is served by one viewer at a time.

## Install
Download the build for your system from the releases or Actions artifacts and unzip it:
- **Windows:** `inkr\inkr.exe`. SmartScreen: *More info > Run anyway*.
- **macOS:** `inkr.app`. The first time: right-click > *Open*.
- **Linux:** `inkr/inkr`.

Your data lives in `~/inkr`:
- `library/inbox/`: drop folders here to import them;
- `library/<dataset>/`: one folder per dataset;
- `viewers.json`: the datasets you opened.

## Run from source
```
pip install -r app/requirements.txt          # Linux: plus PyQt6 PyQt6-WebEngine qtpy (or the system's GTK WebKit + PyGObject)
python3 app/inkr_app.py                      # the app window
python3 server.py STRIP_DIR --port 8810      # or one strip in a browser: http://127.0.0.1:8810
```

## A dataset on disk
```
<dataset>/
  dataset.json        what it is and where it came from
  strip/              layout.json, strip_ct.zarr, strip_ink.zarr (uint8 pyramids), strip.json (settings, paths relative)
  meshes/x_<turn>/    tifxyz meshes (x.tif y.tif z.tif meta.json) the strip images were rendered from
  xsec.zarr           CT planes for the z cross-section panel (optional)
  fibres/*.afv        fibres used for the 3D labels' start depth (optional)
  annotations/        events.jsonl (every edit), labels3d/, exports/
```
`make_pack.py STRIP OUT` makes such a self-contained folder from any strip.
- The image pyramids are re-encoded loss-free (blosc zstd 9).
- Zip or zstd the folder to shrink the meshes and fibres by a further ~60-70 %.

## Build the app
- **Linux:** `app/build.sh`.
- **Windows, macOS and Linux:** the GitHub Actions workflow `.github/workflows/build.yml` builds each one, runs the tests and smoke-tests the built app.
- See `app/README.md`.

## Tests
`python3 test_server.py`, `python3 test_labels.py`, `python3 test_library.py`, `python3 app/smoke_test.py --home TMP --synthetic`.
