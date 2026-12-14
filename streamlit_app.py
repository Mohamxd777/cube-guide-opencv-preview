"""Native OpenCV-first Python application."""
import json

import cv2
import numpy as np
import streamlit as st

from cubeguide.colors import NAMES, ORDER, classify_cube, render_face
from cubeguide.live_ui import render_live_scanner
from cubeguide.player import build_player
from cubeguide.solver import solve_cube, validate_cube
from cubeguide.vision import decode_photo, scan_face
from cubeguide.workflow import INSTRUCTIONS, SCAN_ORDER, demo_scans

st.set_page_config(page_title="Cube Guide · OpenCV", page_icon=":material/view_in_ar:", layout="wide")
for name, default in {"scans": {}, "recognition": None, "solution": None, "scan_epoch": 0, "selected_face": "F", "workspace": "Scan"}.items():
    st.session_state.setdefault(name, default)
if "pending_workspace" in st.session_state:
    st.session_state.workspace = st.session_state.pop("pending_workspace")
if "pending_face" in st.session_state:
    st.session_state.selected_face = st.session_state.pop("pending_face")


def navigate(where):
    st.session_state.pending_workspace = where
    st.rerun()


def save_scan(face, scan):
    st.session_state.scans[face] = scan
    st.session_state.recognition = None
    st.session_state.solution = None
    st.session_state.scan_epoch += 1
    missing = [f for f in SCAN_ORDER if f not in st.session_state.scans]
    st.session_state.selected_face = missing[0] if missing else face


def recognize():
    st.session_state.recognition = classify_cube({f: scan.samples for f, scan in st.session_state.scans.items()})
    st.session_state.solution = None


st.caption("CUBE GUIDE / OPENCV EDITION")
st.title("Scan the cube. See every turn.")
st.markdown("Live OpenCV square-border tracking, automatic face capture, and a fixed-view 3D solution. **No separate color-calibration step.**")
with st.container(horizontal=True):
    if st.button("Try OpenCV demo", icon=":material/play_arrow:"):
        st.session_state.scans = demo_scans()
        recognize()
        navigate("Review")
    if st.button("Start over", icon=":material/restart_alt:"):
        st.session_state.scans = {}
        st.session_state.recognition = None
        st.session_state.solution = None
        st.session_state.scan_epoch += 1
        st.session_state.selected_face = "F"
        navigate("Scan")
st.segmented_control("Workspace", ["Scan", "Review", "Solve"], key="workspace", required=True)
st.progress(len(st.session_state.scans) / 6, text=f"{len(st.session_state.scans)} of 6 faces captured")

if st.session_state.workspace == "Scan":
    left, right = st.columns([1.2, 1], gap="large")
    with right:
        st.subheader("Hold one face toward the camera")
        face = st.selectbox("Face to scan", SCAN_ORDER, format_func=lambda f: f"{NAMES[f].capitalize()} center ({f})", key="selected_face")
        forward, upward, instruction = INSTRUCTIONS[face]
        st.info(instruction, icon=":material/screen_rotation:")
        st.markdown(f"**Toward camera:** {forward} center  ·  **Pointing up:** {upward} center")
        st.caption("Rotate the entire cube between scans, keeping the sticker layers unchanged. During solving, the entire cube stays still.")
        st.markdown("**How recognition works**")
        st.markdown("Show all nine sticker squares. OpenCV outlines their borders and saves the face automatically after a steady hold. Follow the next holding instruction without pressing a shutter. The six scanned centers define the color references.")
        st.caption("Counts are a constraint, not proof of correct recognition. Review flagged stickers before solving.")
        with st.expander("Upload alignment and detection"):
            auto = st.checkbox("Automatically detect the face outline", value=True)
            fraction = st.slider("Centered-square size when detection is off or fails", 30, 95, 72) / 100
            rotation = st.selectbox("Rotate captured photo clockwise", [0, 90, 180, 270])
            mirror = st.checkbox("Unmirror an already mirrored photo", value=False, help="Leave off for normal camera photos. Enable only if left/right are reversed in the saved photo.")
    with left:
        source = st.segmented_control("Scan mode", ["Live camera", "Upload photo"], default="Live camera", key="photo_source")
        st.caption("Camera frames are sent to this Streamlit server for OpenCV processing. Frames stay in session memory and are not written to disk. Audio is never requested.")
        key = f"photo_{face}_{st.session_state.scan_epoch}"
        if source == "Live camera":
            st.caption("Border tracking: dashed orange = candidate squares; solid cyan/yellow = complete 3×3 grid. Hold steady for automatic capture.")
            render_live_scanner()
            photo = None
        else:
            photo = st.file_uploader("Upload this face", type=["jpg", "jpeg", "png"], key=key)
        if photo is not None:
            try:
                rgb = decode_photo(photo.getvalue())
                if mirror:
                    rgb = cv2.flip(rgb, 1)
                if rotation:
                    rgb = np.ascontiguousarray(np.rot90(rgb, -(rotation // 90)))
                scan = scan_face(rgb, auto=auto, crop_fraction=fraction)
                st.image(scan.overlay, alt="Face boundary and nine sticker sample points", width="stretch")
                for warning in scan.warnings:
                    st.warning(warning)
                st.image(scan.warped, alt="Perspective-corrected cube face", caption="Check the crop includes exactly one complete face", width=260)
                st.button("Use this face →", type="primary", disabled=not scan.usable, on_click=save_scan, args=(face, scan))
            except (ValueError, cv2.error) as exc:
                st.error(str(exc))
    if len(st.session_state.scans) == 6 and st.button("Recognize all colors →", type="primary"):
        recognize()
        navigate("Review")

elif st.session_state.workspace == "Review":
    if len(st.session_state.scans) != 6:
        st.info("Scan six faces or load the demo to review a cube.")
        st.stop()
    if st.session_state.recognition is None:
        recognize()
    result = st.session_state.recognition
    st.subheader("Review the recognized cube")
    for warning in result.warnings:
        st.warning(warning)
    if result.uncertain:
        st.warning(f"{len(result.uncertain)} stickers need closer review. Correct their colors below, or retake their faces.")
    else:
        st.success("The sticker matches are well separated. Check the images against your physical cube before solving.")
    for col, f in zip(st.columns(6), ORDER):
        i = ORDER.index(f)
        with col:
            st.image(render_face(result.facelets[i * 9:i * 9 + 9]), alt=f"Recognized {NAMES[f]} center face", caption=f"{f} · {NAMES[f]}", width="stretch")
    rows = [{"Face": ORDER[i // 9], "Sticker": i % 9 + 1, "Color": NAMES[c], "Match": round(float(result.confidence[i]), 2), "Review": i in result.uncertain} for i, c in enumerate(result.facelets) if i % 9 != 4]
    with st.expander("Correct sticker colors", expanded=bool(result.uncertain)):
        edited = st.data_editor(rows, key=f"editor_{st.session_state.scan_epoch}", hide_index=True, disabled=["Face", "Sticker", "Match", "Review"], column_config={"Color": st.column_config.SelectboxColumn(options=list(NAMES.values()), required=True), "Match": st.column_config.NumberColumn(help="Relative match separation, not a statistical probability")})
    corrected = list(result.facelets)
    by_name = {name: f for f, name in NAMES.items()}
    for row in edited:
        if row["Face"] not in ORDER or row["Color"] not in by_name or not 1 <= int(row["Sticker"]) <= 9 or int(row["Sticker"]) == 5:
            st.error("Invalid sticker edit.")
            st.stop()
        corrected[ORDER.index(row["Face"]) * 9 + int(row["Sticker"]) - 1] = by_name[row["Color"]]
    facelets = "".join(corrected)
    valid = True
    try:
        validate_cube(facelets)
    except ValueError as exc:
        valid = False
        st.error(f"Cube check: {exc}")
    if st.button("Calculate my solution →", type="primary", disabled=not valid):
        try:
            with st.spinner("Preparing the Python solver and verifying your solution. First use can take a minute…"):
                st.session_state.solution = solve_cube(facelets)
            navigate("Solve")
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
    report = {"facelets": facelets, "uncertain_stickers": result.uncertain, "warnings": result.warnings, "rgb_samples": {f: scan.samples.tolist() for f, scan in st.session_state.scans.items()}}
    st.download_button("Download scan diagnostics", json.dumps(report, indent=2), "cube-scan.json", mime="application/json")
    st.caption("Strong glare, mixed light or severe camera white-balance shifts can still make colors ambiguous. Retake affected faces rather than trusting forced color counts.")

else:
    if st.session_state.solution is None:
        st.info("Review your scanned cube and calculate a solution first.")
    else:
        st.subheader("Follow the layers. Keep the cube still.")
        st.caption("Python has verified this entire solution. Confirm each move after you make it on your cube; camera move verification is manual.")
        st.iframe(build_player(st.session_state.solution), height="content", alt="Fixed-view 3D guide for the Python-calculated solution")
