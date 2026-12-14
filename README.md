# Cube Guide · OpenCV public preview

An independent public preview of the Python/OpenCV edition of Cube Guide. This repository is a source snapshot from OpenCV branch commit `ad2fe7b`; it contains no history from the original repository and does not update the original app.

## Run locally

Use Python 3.11–3.13:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Choose **Try OpenCV demo** to try the complete workflow without a camera.

## What it does

- Guides six camera photos or image uploads in the correct holding orientation.
- Uses OpenCV to locate and straighten each face, reject poor-quality images, and read nine sticker samples.
- Uses the scanned centers as automatic color references, then matches all 54 stickers together. No separate calibration session, Keras, TensorFlow, pretrained model, or external API is needed.
- Flags uncertain color matches and lets you correct stickers before solving.
- Validates the cube, solves it in Python, and verifies every intermediate state.
- Shows smooth 3D turns from a fixed viewpoint. Keep white on top and green facing you throughout solving; only the named layer moves.

## Limitations and privacy

Lighting-aware recognition is not guaranteed in every environment. Glare, very dim light, mixed lighting, and changing camera white balance can still confuse colors. Check the crop and review all recognized stickers. Balanced color counts alone do not prove the scan is correct. Camera capture and move confirmation are manual; continuous video tracking is not implemented.

Photos are sent to the Streamlit server for OpenCV processing and kept in session memory. The application does not save photos to disk or send them to external APIs. Downloaded diagnostics include RGB samples and cube state, not photos. Only solver lookup tables are cached on disk, under `.cache/solver` by default. The first solve can take around a minute to initialize those tables.

The live camera and captured camera preview are mirrored horizontally. OpenCV reads the original photo orientation for correct cube sticker ordering. The optional **Unmirror an already mirrored photo** control is only for input images that are already reversed, not for this display effect.

## Test

```sh
python -m unittest discover -s tests -v
```

The suite covers perspective correction, synthetic lighting changes, invalid scans, balanced color matching, native UI workflow and verified Python solving. Real-camera testing remains necessary.

## Streamlit deployment

- Repository: `Mohamxd777/cube-guide-opencv-preview`
- Branch: `preview`
- Entry point: `streamlit_app.py`
- Python: `3.13`
- Secrets: none

Vision uses [OpenCV](https://docs.opencv.org/4.x/); solving uses [rubik-solver-py](https://pypi.org/project/rubik-solver-py/0.1.1/). This two-phase solver does not promise shortest possible solutions.
