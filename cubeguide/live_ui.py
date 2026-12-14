"""Inline CCv2 camera transport: raw frames over Streamlit, OpenCV on the server."""
import base64
import time

import cv2
import streamlit as st
import streamlit.components.v2 as components

from .colors import NAMES, classify_cube
from .live import StableFaceTracker, detect_sticker_grid, sticker_candidates
from .vision import decode_photo
from .workflow import INSTRUCTIONS, SCAN_ORDER

_CAMERA = components.component(
    "cube_live_camera",
    html="""
<section class="camera">
  <div class="heading"><strong id="target"></strong><span id="count"></span></div>
  <div class="viewport"><video id="video" autoplay muted playsinline></video><canvas id="overlay"></canvas><p id="placeholder">Start the camera and show one complete 3×3 face.</p></div>
  <div class="controls"><button id="start" type="button">Start live camera</button><button id="stop" type="button" disabled>Stop camera</button></div>
  <progress id="stability" max="1" value="0" aria-label="Face stability"></progress>
  <p id="message" role="status" aria-live="polite">Camera is stopped.</p>
  <p class="note">Mirrored view. Dashed orange lines show candidate borders; solid cyan/yellow lines show a detected 3×3 face. Hold still until it saves.</p>
</section>
""",
    css="""
.camera{border:1px solid var(--st-border-color,#30363d);border-radius:14px;overflow:hidden;color:var(--st-text-color,#e6edf3);font:14px system-ui;background:var(--st-secondary-background-color,#161b22)}
.heading{display:flex;justify-content:space-between;gap:12px;padding:17px;color:#64e7ed;font-size:12px}.viewport{position:relative;aspect-ratio:4/3;background:#080e20}.viewport video{position:absolute;inset:0;width:100%;height:100%;object-fit:fill;display:block;transform:scaleX(-1)}.viewport canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;transform:scaleX(-1)}#placeholder{position:absolute;inset:0;display:grid;place-items:center;padding:25px;text-align:center;color:#9da7b3}.controls{display:flex;gap:10px;padding:16px}button{font:inherit;border:1px solid #30363d;border-radius:8px;padding:11px 14px;cursor:pointer;background:#21262d;color:#e6edf3}#start{background:#64e7ed;color:#080e20;font-weight:700}button:disabled{opacity:.45;cursor:not-allowed}button:focus-visible{outline:2px solid #ae9cff;outline-offset:3px}progress{display:block;width:calc(100% - 32px);height:8px;margin:0 16px;accent-color:#64e7ed}#message{padding:0 16px;line-height:1.6;color:#ae9cff;min-height:42px}.note{padding:0 16px 12px;font-size:12px;line-height:1.6;color:#9da7b3}
""",
    js="""
const instances = new WeakMap();
export default function(component) {
  const root=component.parentElement;
  let state=instances.get(root);
  if(!state){
    const find=id=>root.querySelector('#'+id);
    state={video:find('video'),overlay:find('overlay'),start:find('start'),stop:find('stop'),message:find('message'),placeholder:find('placeholder'),stream:null,pending:null,lastSent:0,seq:0,epoch:null,component,feedback:{}};
    instances.set(root,state);
    state.stopMedia=()=>{state.stream?.getTracks().forEach(track=>track.stop());state.stream=null;state.video.srcObject=null;state.pending=null;state.start.disabled=false;state.stop.disabled=true;state.placeholder.style.display='grid';state.message.textContent='Camera is stopped.';state.overlay.getContext('2d').clearRect(0,0,state.overlay.width,state.overlay.height);};
    state.start.onclick=async()=>{
      state.start.disabled=true;
      try{
        if(!navigator.mediaDevices?.getUserMedia)throw Error('Use HTTPS and allow camera access.');
        const stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:{ideal:640},height:{ideal:480}},audio:false});
        if(!(root.host||root).isConnected){stream.getTracks().forEach(t=>t.stop());return;}
        state.stream=stream;state.video.srcObject=stream;await state.video.play();state.video.parentElement.style.aspectRatio=state.video.videoWidth+'/'+state.video.videoHeight;state.streamId=crypto.randomUUID();state.seq=0;state.pending=null;state.stop.disabled=false;state.placeholder.style.display='none';state.message.textContent='Looking for nine sticker squares…';
      }catch(error){state.stopMedia();state.message.textContent='Could not open the camera. '+error.message;}
    };
    state.stop.onclick=state.stopMedia;
    state.capture=document.createElement('canvas');
    state.timer=setInterval(()=>{
      if(!(root.host||root).isConnected){state.stopMedia();clearInterval(state.timer);return;}
      if(!state.stream||state.video.readyState<2)return;
      const now=performance.now();
      if(state.pending&&now-state.lastSent<8000)return;
      if(now-state.lastSent<300)return;
      const width=Math.min(640,state.video.videoWidth),height=Math.round(width*state.video.videoHeight/state.video.videoWidth);
      state.capture.width=width;state.capture.height=height;state.capture.getContext('2d').drawImage(state.video,0,0,width,height);
      const data=state.component.data;
      const packet={jpeg:state.capture.toDataURL('image/jpeg',.72).split(',')[1],seq:++state.seq,stream:state.streamId,face:data.face,epoch:data.epoch};
      state.pending=packet.stream+':'+packet.seq;state.lastSent=now;
      state.component.setStateValue('frame',packet);
    },75);
    state.pagehide=()=>state.stopMedia();addEventListener('pagehide',state.pagehide);
  }
  state.component=component;
  const data=component.data||{},feedback=data.feedback||{};
  if(data.epoch!==state.epoch){state.epoch=data.epoch;state.pending=null;}
  if(data.ack===state.pending)state.pending=null;
  root.querySelector('#target').textContent=data.instruction||'Show the next cube face';
  root.querySelector('#count').textContent=(data.count||0)+'/6 saved';
  root.querySelector('#stability').value=feedback.progress||0;
  if(state.stream)state.message.textContent=feedback.message||'Looking for nine sticker squares…';
  if(state.video.videoWidth){
    const canvas=state.overlay;canvas.width=state.video.videoWidth;canvas.height=state.video.videoHeight;
    const ctx=canvas.getContext('2d');ctx.lineWidth=3;ctx.setLineDash(feedback.candidates?[7,5]:[]);ctx.strokeStyle=feedback.candidates?'#ffad55':feedback.progress>=1?'#43a879':feedback.progress>0?'#f4d34d':'#64e7ed';
    for(const square of feedback.squares||[]){ctx.beginPath();square.forEach(([x,y],i)=>i?ctx.lineTo(x*canvas.width,y*canvas.height):ctx.moveTo(x*canvas.width,y*canvas.height));ctx.closePath();ctx.stroke();}
  }
  return ()=>queueMicrotask(()=>{if(!(root.host||root).isConnected){state.stopMedia();clearInterval(state.timer);removeEventListener('pagehide',state.pagehide);instances.delete(root);}});
}
""",
)


def _frame_packet():
    value = st.session_state.get("live_camera", {})
    return value.get("frame") if isinstance(value, dict) else getattr(value, "frame", None)


@st.fragment
def render_live_scanner():
    session = st.session_state
    face, epoch = session.selected_face, session.scan_epoch
    if "live_tracker" not in session:
        session.live_tracker = StableFaceTracker()
    packet = _frame_packet()
    feedback = session.get("live_feedback", {"message": "Looking for nine sticker squares…", "progress": 0, "squares": []})
    ack = None
    if isinstance(packet, dict):
        identity = (packet.get("stream"), packet.get("seq"), packet.get("epoch"))
        ack = f"{packet.get('stream')}:{packet.get('seq')}"
        if identity != session.get("live_last_frame"):
            session.live_last_frame = identity
            if packet.get("face") == face and packet.get("epoch") == epoch:
                try:
                    jpeg = packet.get("jpeg", "")
                    if not isinstance(jpeg, str) or len(jpeg) > 500_000:
                        raise ValueError("Camera frame is too large.")
                    rgb = decode_photo(base64.b64decode(jpeg, validate=True))
                    candidates = sticker_candidates(rgb)
                    grid = detect_sticker_grid(rgb, candidates)
                    feedback, capture = session.live_tracker.update(grid, target=(face, epoch, packet.get("stream")), captured=session.scans, shape=rgb.shape, now=time.monotonic())
                    if grid is None:
                        h, w = rgb.shape[:2]
                        feedback["candidates"] = True
                        feedback["squares"] = [(quad / [w, h]).tolist() for _, quad, _ in candidates]
                        feedback["message"] = f"{len(candidates)} candidate borders found. Show one complete face; move closer or tilt slightly."
                    if capture is not None:
                        session.scans[face] = capture
                        session.scan_epoch += 1
                        session.recognition = None
                        session.solution = None
                        session.live_feedback = {"message": "Face saved. Rotate to the next instructed center.", "progress": 0, "squares": []}
                        missing = [f for f in SCAN_ORDER if f not in session.scans]
                        if missing:
                            session.pending_face = missing[0]
                        else:
                            session.recognition = classify_cube({f: scan.samples for f, scan in session.scans.items()})
                            session.pending_workspace = "Review"
                        st.rerun(scope="app")
                except (ValueError, TypeError, cv2.error) as exc:
                    session.live_tracker.reset()
                    feedback = {"message": f"Frame could not be read: {exc}", "progress": 0, "squares": []}
            session.live_feedback = feedback
    _, upward, _ = INSTRUCTIONS[face]
    _CAMERA(
        key="live_camera",
        data={"face": face, "epoch": epoch, "instruction": f"Show {NAMES[face]} center · {upward} pointing up", "count": len(session.scans), "feedback": feedback, "ack": ack},
        default={"frame": None},
        on_frame_change=lambda: None,
    )

