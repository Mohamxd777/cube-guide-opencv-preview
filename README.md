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

- Guides a continuous camera scan through all six faces, with image upload available as a fallback.
- Detects the borders of all nine sticker squares, verifies their planar 3×3 arrangement, and draws their outlines over the mirrored live feed.
- Automatically saves a face after a steady hold of at least 1.25 seconds and five analyzed frames. Motion, focus loss, glare or a missing square resets the hold. Previously scanned centers are blocked from filling the next face.
- Uses OpenCV to straighten each detected face and combine sticker samples from several frames.
- Uses the scanned centers as automatic color references, then matches all 54 stickers together. No separate calibration session, Keras, TensorFlow, pretrained model, or external API is needed.
- Flags uncertain color matches and lets you correct stickers before solving.
- Validates the cube, solves it in Python, and verifies every intermediate state.
- Shows smooth 3D turns from a fixed viewpoint. Keep white on top and green facing you throughout solving; only the named layer moves.

## Limitations and privacy

Lighting-aware recognition is not guaranteed in every environment. Glare, very dim light, mixed lighting, and changing camera white balance can still confuse colors. All nine sticker borders must be visible and roughly face the camera; heavy hand occlusion, worn borders, patterned backgrounds or extreme angles can prevent detection. Review all recognized stickers. Balanced color counts alone do not prove the scan is correct. Camera face capture is automatic, while physical move confirmation remains manual.

Camera frames are sent over the existing Streamlit connection for Python/OpenCV processing. The browser keeps at most one frame awaiting analysis and limits sending to about three frames per second; the server retains only the latest packet, a bounded window of sticker samples, and the six accepted scans in session memory. Audio is never requested. Camera tracks stop when the scanner unmounts or the user presses Stop. No video, photos or frames are written to disk or sent to external APIs. Downloaded diagnostics include RGB samples and cube state, not photos. Only solver lookup tables are cached on disk, under `.cache/solver` by default. The first solve can take around a minute to initialize those tables.

The live feed and detected-border overlay are mirrored horizontally. OpenCV reads the original frame orientation for correct cube sticker ordering. Upload controls for rotation and unmirroring apply only to uploaded photos.

## Live scanning

Choose **Live camera**, press **Start live camera**, and allow camera access. Follow the center-color and upward-facing instructions. Fit the entire face in view, keep fingers off the sticker borders, and hold still until the stability bar completes. The face saves and the next instruction appears automatically. Rotate the whole cube to show that next face, keeping layers unchanged. After all six faces, the camera stops and color review opens automatically.

The live scanner uses an inline Streamlit Components v2 camera component and a Python fragment. It sends lightweight JPEG frames rather than opening a separate WebRTC connection, so no STUN/TURN server or extra video-streaming dependency is required. Analysis speed depends on your connection and server load; the browser's camera preview remains continuous between analyzed frames.

## Test

```sh
python -m unittest discover -s tests -v
```

The suite covers nine-square and perspective detection, incomplete-grid rejection, temporal stability, movement/glare rejection, duplicate-face prevention, synthetic lighting changes, invalid scans, balanced color matching, native UI workflow and verified Python solving. A browser integration check also exercised one continuous synthetic camera stream through all six automatic captures, review and solving. Real-camera testing remains necessary.

## Streamlit deployment

- Repository: `Mohamxd777/cube-guide-opencv-preview`
- Branch: `preview`
- Entry point: `streamlit_app.py`
- Python: `3.13`
- Secrets: none

Vision uses [OpenCV](https://docs.opencv.org/4.x/); solving uses [rubik-solver-py](https://pypi.org/project/rubik-solver-py/0.1.1/). This two-phase solver does not promise shortest possible solutions.
