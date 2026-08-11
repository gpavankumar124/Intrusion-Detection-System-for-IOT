"""
ids_dl.py - Temporal (deep-learning) IDS server + live dashboard.

Drop-in replacement for ids_ml.py.  Same wire interface so the ESP32 and
ai_controller_ml.py need no changes:

    POST /            <- ESP32 posts a JSON reading
    GET  /feedback    -> "1" if the attack is currently detected, else "0"

What is new:
app.route
    * It keeps a sliding WINDOW of recent messages per stream and scores the
      *window* with a deep temporal autoencoder (ids_common.TemporalAutoencoder),
      so a slow stealth drift - invisible to a per-message model - is caught.
    * An "evidence" accumulator (CUSUM style) adds up small clues across many
      messages, exactly like the green line in the dashboard.  It crosses the
      alarm level during a sustained stealth attack; the old per-message model
      never does.
    * It also runs the OLD IsolationForest (ids_model.pkl) side-by-side so the
      dashboard can show "old system vs new system" on the same data.

    GET  /            -> live dashboard (open http://127.0.0.1:8080/)
    GET  /state       -> JSON history the dashboard polls
    Demo controls (so you can reproduce the screenshots without hardware):
    GET  /sim/start, /sim/stop, /attack/start, /attack/stop, /reset

Run:  python ids_dl.py       (listens on 0.0.0.0:8080)
"""

import json
import math
import os
import csv
import threading
import time
from collections import deque

import numpy as np
import joblib
from flask import Flask, request, jsonify, Response

from ids_common import (
    WINDOW, FEATURE_ORDER, window_features, TemporalAutoencoder,
)

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
AE = TemporalAutoencoder.load("dl_ids_model.npz")   # the new temporal model

# The old per-message model, kept only for side-by-side comparison.
try:
    OLD_MODEL = joblib.load("ids_model.pkl")
    OLD_SCALER = joblib.load("scaler.pkl")
except Exception as e:            # pragma: no cover
    OLD_MODEL = OLD_SCALER = None
    print("[warn] old IsolationForest not loaded:", e)

# --------------------------------------------------------------------------- #
# Detection tuning
# --------------------------------------------------------------------------- #
ALARM_LEVEL = 50.0     # evidence line fires here (0..100 scale)
EVIDENCE_GAIN = 7.0    # how fast evidence moves per message
ANOM_BIAS = 0.40       # a>bias adds evidence, a<bias lets it decay
EVIDENCE_LEAK = 0.90   # decay applied only when calm, so the alarm clears fast
HISTORY = 240          # points kept for the dashboard

LOG_FILE = "data_dl.csv"

# --------------------------------------------------------------------------- #
# Live state (single logical device for the demo)
# --------------------------------------------------------------------------- #
lock = threading.Lock()
buf = deque(maxlen=WINDOW)          # recent raw readings
evidence = 0.0                      # new-system cumulative evidence (0..100)
last_detection = 0                  # what /feedback returns

hist = {                            # ring buffers for the dashboard
    "t": deque(maxlen=HISTORY),          # wall-clock label
    "temp": deque(maxlen=HISTORY),       # reported temperature
    "new_ev": deque(maxlen=HISTORY),     # new system evidence
    "old_su": deque(maxlen=HISTORY),     # old system per-message suspicion
    "attack": deque(maxlen=HISTORY),     # was attack active for this point
}

# per-run counters (reset when an attack run starts)
counts = {"caught": 0, "slipped": 0, "old_caught": 0}
attack_active = False

# Live mode: flips on as soon as a real ESP32 reading (carrying a "phase"
# label) arrives, so the dashboard drives itself off real traffic instead of
# the built-in simulator/manual buttons.
live_mode = False
_prev_phase = "normal"

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        csv.writer(f).writerow(FEATURE_ORDER + ["new_evidence", "new_alarm",
                                                "old_detected", "attack_active"])


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def _old_scores(features):
    """Return (per-message detected 0/1, suspicion 0..100) from the old model."""
    if OLD_MODEL is None:
        return 0, 0.0
    X = OLD_SCALER.transform([features])
    pred = OLD_MODEL.predict(X)[0]                 # -1 anomaly / 1 normal
    score = float(OLD_MODEL.decision_function(X)[0])
    detected = 1 if pred == -1 else 0
    # map score -> 0..100 suspicion (normal scores are positive -> low suspicion)
    suspicion = float(np.clip(35.0 - 250.0 * score, 0.0, 100.0))
    return detected, suspicion


def _apply_live_phase(phase):
    """Drive attack_active + the scoreboard from the ESP32's own phase label.

    The real ESP32 cycles NORMAL -> STEALTH -> AGGRESSIVE -> RESET on its own,
    so in a live demo nobody clicks the buttons: we read the ground-truth phase
    straight off the wire.  Caller already holds `lock`.
    """
    global attack_active, live_mode, _prev_phase
    live_mode = True
    _sim["on"] = False                      # a real feed silences the simulator
    is_attack = phase in ("stealth", "aggressive")
    was_attack = _prev_phase in ("stealth", "aggressive")
    if is_attack and not was_attack:        # attack just started -> fresh score
        counts.update(caught=0, slipped=0, old_caught=0)
    attack_active = is_attack
    _prev_phase = phase


def process_reading(data):
    """Core pipeline shared by real POSTs and the built-in simulator."""
    global evidence, last_detection

    features = [data.get(k, d) for k, d in
                zip(FEATURE_ORDER, [25, 60, 0, 40, 80, 1, 1000])]

    with lock:
        # A real ESP32 reading carries a "phase" label -> run in live mode.
        phase = data.get("phase")
        if phase is not None:
            _apply_live_phase(phase)

        buf.append({k: data.get(k, d) for k, d in
                    zip(FEATURE_ORDER, [25, 60, 0, 40, 80, 1, 1000])})

        # ---- NEW temporal model ----
        if len(buf) == WINDOW:
            err = float(AE.recon_error(window_features(list(buf)))[0])
            anom = _sigmoid((err - AE.threshold) / (0.5 * AE.threshold + 1e-9))
        else:
            anom = 0.0                              # not enough history yet
        # Asymmetric: accumulate fast while a window looks anomalous, but let
        # the evidence leak away quickly once things are calm again.
        delta = EVIDENCE_GAIN * (anom - ANOM_BIAS)
        if delta >= 0:
            evidence = float(np.clip(evidence + delta, 0.0, 100.0))
        else:
            evidence = float(np.clip(evidence * EVIDENCE_LEAK + delta, 0.0, 100.0))
        new_alarm = 1 if evidence >= ALARM_LEVEL else 0

        # ---- OLD per-message model ----
        old_det, old_su = _old_scores(features)

        # ---- authoritative detection for /feedback = the temporal decision ----
        last_detection = new_alarm

        # ---- per-run scoreboard (only while an attack is declared) ----
        if attack_active:
            if new_alarm:
                counts["caught"] += 1
            else:
                counts["slipped"] += 1
            if old_det:
                counts["old_caught"] += 1

        # ---- dashboard history ----
        hist["t"].append(time.strftime("%H:%M:%S"))
        hist["temp"].append(round(float(features[0]), 2))
        hist["new_ev"].append(round(evidence, 1))
        hist["old_su"].append(round(old_su, 1))
        hist["attack"].append(1 if attack_active else 0)

        with open(LOG_FILE, "a", newline="") as f:
            csv.writer(f).writerow(features + [round(evidence, 2), new_alarm,
                                               old_det, int(attack_active)])

    return new_alarm, evidence


# --------------------------------------------------------------------------- #
# Built-in simulator (reproduces the screenshots without an ESP32)
# --------------------------------------------------------------------------- #
_sim = {"on": False, "t": 25.0, "h": 60.0, "so": 40.0, "ba": 80.0}


def _sim_reading():
    """One synthetic reading; drifts (stealth) while attack_active, else normal."""
    rng = np.random
    if attack_active:
        drift = 0.1 + 1 * 0.1
        _sim["t"] = min(_sim["t"] + drift, 32)
        _sim["h"] = min(_sim["h"] + drift * 0.5, 70)
        _sim["so"] = min(_sim["so"] + drift * 0.7, 50)
        _sim["ba"] -= drift * 0.2
    else:
        _sim["t"] = 25 + rng.uniform(-1, 2)
        _sim["h"] = 60 + rng.uniform(-2, 2)
        _sim["so"] = 40 + rng.uniform(-2, 2)
        _sim["ba"] = 80 + rng.uniform(-1, 1)
    return {
        "device": "sim", "temperature": round(float(_sim["t"]), 2),
        "humidity": round(float(_sim["h"]), 2), "movement": int(rng.randint(0, 2)),
        "sound_level": round(float(_sim["so"]), 2),
        "battery": round(float(_sim["ba"]), 2), "fuzz": 1, "interval": 1000,
    }


def _sim_loop():
    while True:
        if _sim["on"]:
            process_reading(_sim_reading())
        time.sleep(0.4)


threading.Thread(target=_sim_loop, daemon=True).start()


# --------------------------------------------------------------------------- #
# Flask app
# --------------------------------------------------------------------------- #
app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def root():
    if request.method == "POST":
        try:
            data = json.loads(request.data.decode())
            process_reading(data)
        except Exception as e:
            print("Error:", e)
        return "OK", 200
    return Response(DASHBOARD_HTML, mimetype="text/html")


@app.route("/feedback")
def feedback():
    return str(last_detection)


@app.route("/state")
def state():
    with lock:
        total = counts["caught"] + counts["slipped"]
        rate = (counts["caught"] / total * 100.0) if total else 0.0
        return jsonify({
            "t": list(hist["t"]), "temp": list(hist["temp"]),
            "new_ev": list(hist["new_ev"]), "old_su": list(hist["old_su"]),
            "attack": list(hist["attack"]),
            "alarm": ALARM_LEVEL, "attack_active": attack_active,
            "sim": _sim["on"], "evidence": round(evidence, 1),
            "caught": counts["caught"], "slipped": counts["slipped"],
            "old_caught": counts["old_caught"], "rate": round(rate, 0),
            "live": live_mode, "detected": last_detection,
        })


@app.route("/attack/start")
def attack_start():
    global attack_active
    counts.update(caught=0, slipped=0, old_caught=0)
    _sim.update(t=25.0, h=60.0, so=40.0, ba=80.0)
    attack_active = True
    return "attack on"


@app.route("/attack/stop")
def attack_stop():
    global attack_active, evidence
    attack_active = False
    return "attack off"


@app.route("/sim/start")
def sim_start():
    _sim["on"] = True
    return "sim on"


@app.route("/sim/stop")
def sim_stop():
    _sim["on"] = False
    return "sim off"


@app.route("/reset")
def reset():
    global evidence, attack_active, live_mode, _prev_phase, last_detection
    with lock:
        buf.clear()
        for k in hist:
            hist[k].clear()
        evidence = 0.0
        attack_active = False
        live_mode = False
        _prev_phase = "normal"
        last_detection = 0
        counts.update(caught=0, slipped=0, old_caught=0)
    return "reset"


# --------------------------------------------------------------------------- #
# Dashboard (self-contained: no external JS/CSS)
# --------------------------------------------------------------------------- #
DASHBOARD_HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>IoT IDS - stealth attack detection</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 :root{--bg:#0b0f17;--panel:#111827;--line:#1f2937;--txt:#e5e7eb;--mut:#9ca3af;
  --orange:#f59e0b;--green:#34d399;--grey:#6b7280;--red:#ef4444;--alarm:#fbbf24;}
 *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--txt);
  font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
 .wrap{max-width:1200px;margin:0 auto;padding:20px}
 h1{font-size:18px;margin:0 0 4px} .sub{color:var(--mut);font-size:13px;margin-bottom:16px}
 .bar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:18px}
 button{background:#1f2937;color:var(--txt);border:1px solid #374151;border-radius:8px;
  padding:9px 14px;font-size:13px;cursor:pointer} button:hover{background:#374151}
 button.on{background:#2563eb;border-color:#2563eb}
 .badge{padding:9px 14px;border-radius:8px;font-size:13px;font-weight:600}
 .badge.run{background:#3f1d1d;color:#fca5a5;border:1px solid #7f1d1d}
 .badge.idle{background:#12241a;color:#6ee7b7;border:1px solid #14532d}
 .banner{display:flex;align-items:center;gap:12px;border-radius:12px;padding:14px 18px;
  margin-bottom:16px;font-size:19px;font-weight:700;border:1px solid}
 .banner.ok{background:#0e2018;color:#6ee7b7;border-color:#14532d}
 .banner.alert{background:#2a0f0f;color:#fca5a5;border-color:#7f1d1d;animation:pulse 1.1s ease-in-out infinite}
 .banner .src{margin-left:auto;font-size:12.5px;font-weight:600;color:var(--mut)}
 .dot{width:13px;height:13px;border-radius:50%;display:inline-block}
 .dot.ok{background:var(--green)} .dot.alert{background:var(--red)}
 @keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,.45)}50%{box-shadow:0 0 0 8px rgba(239,68,68,0)}}
 .panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;
  padding:16px 18px;margin-bottom:18px}
 .panel h2{font-size:15px;margin:0 0 2px} .panel p{color:var(--mut);font-size:12.5px;margin:2px 0 12px}
 .tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px}
 .tile{background:#0e1524;border:1px solid var(--line);border-radius:10px;padding:12px 14px}
 .tile .k{color:var(--mut);font-size:12px} .tile .v{font-size:26px;font-weight:700;margin-top:4px}
 .green{color:var(--green)} .red{color:var(--red)}
 canvas{width:100%;height:280px;display:block}
 .legend{display:flex;gap:18px;justify-content:center;font-size:12.5px;color:var(--mut);margin-bottom:6px}
 .sw{display:inline-block;width:22px;height:0;border-top-width:3px;border-top-style:solid;vertical-align:middle;margin-right:6px}
</style></head><body><div class="wrap">
 <h1>IoT sensor intrusion detection - stealth attack</h1>
 <div class="sub">New temporal deep-learning IDS (ids_dl.py) vs the old per-message model (ids_ml.py), on the same live data.</div>

 <div id="banner" class="banner ok"><span class="dot ok"></span><span class="txt">&#10003; Traffic normal</span><span class="src">source: idle</span></div>

 <div class="bar">
   <button id="simBtn" onclick="toggleSim()">Start live simulation</button>
   <button id="atkBtn" onclick="toggleAtk()">Start stealth attack</button>
   <button onclick="api('/reset')">Reset</button>
   <span id="status" class="badge idle">idle</span>
 </div>

 <div class="panel">
   <h2>1 &middot; What the sensor is reporting</h2>
   <p>The orange line is the reported temperature. During a stealth attack it never leaves the device's usual range (grey band) &mdash; each single reading looks fine. The red shading marks where the new system has raised the alarm.</p>
   <div class="legend"><span><span class="sw" style="border-color:var(--orange)"></span>Reported temperature</span>
     <span><span class="sw" style="border-color:var(--grey);border-top-style:dashed"></span>usual range</span></div>
   <canvas id="c1"></canvas>
 </div>

 <div class="panel">
   <h2>2 &middot; Which system notices?</h2>
   <p>The new system adds up small clues across many messages, so its evidence line climbs during a slow attack and crosses the alarm. The old system judges one message at a time, so a stealth drift never trips it.</p>
   <div class="tiles">
     <div class="tile"><div class="k">Caught (this run)</div><div class="v green" id="caught">0</div></div>
     <div class="tile"><div class="k">Slipped through (this run)</div><div class="v red" id="slipped">0</div></div>
     <div class="tile"><div class="k">Live catch rate</div><div class="v" id="rate">0%</div></div>
     <div class="tile"><div class="k">Old system caught (this run)</div><div class="v" id="oldc">0</div></div>
   </div>
   <div class="legend"><span><span class="sw" style="border-color:var(--green)"></span>New system &mdash; evidence over many messages</span>
     <span><span class="sw" style="border-color:var(--grey);border-top-style:dashed"></span>Old system &mdash; one message at a time</span>
     <span><span class="sw" style="border-color:var(--alarm);border-top-style:dashed"></span>alarm level</span></div>
   <canvas id="c2"></canvas>
 </div>
</div>
<script>
let SIM=false, ATK=false;
function api(u){return fetch(u).then(r=>r.text())}
function toggleSim(){SIM=!SIM;api(SIM?'/sim/start':'/sim/stop')}
function toggleAtk(){ATK=!ATK;api(ATK?'/attack/start':'/attack/stop')}

function line(ctx,W,H,arr,color,dash,ymin,ymax,fill){
  if(arr.length<2)return;
  ctx.save();ctx.beginPath();ctx.setLineDash(dash||[]);ctx.lineWidth=2.4;ctx.strokeStyle=color;
  const n=arr.length,sx=W/(n-1),sy=v=>H-((v-ymin)/(ymax-ymin))*H;
  arr.forEach((v,i)=>{const x=i*sx,y=sy(v);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});
  ctx.stroke();
  if(fill){ctx.lineTo(W,H);ctx.lineTo(0,H);ctx.closePath();ctx.globalAlpha=.12;ctx.fillStyle=color;ctx.fill()}
  ctx.restore();
}
function shade(ctx,W,H,attack,color){
  const n=attack.length;if(n<2)return;const sx=W/(n-1);ctx.save();ctx.globalAlpha=.14;ctx.fillStyle=color;
  let i=0;while(i<n){if(attack[i]){let j=i;while(j<n&&attack[j])j++;ctx.fillRect(i*sx,0,(j-i)*sx,H);i=j}else i++}ctx.restore();
}
function grid(ctx,W,H,ymin,ymax,label){
  ctx.save();ctx.strokeStyle='#1f2937';ctx.fillStyle='#6b7280';ctx.font='11px sans-serif';ctx.lineWidth=1;
  for(let k=0;k<=5;k++){const y=H*k/5,val=(ymax-(ymax-ymin)*k/5);
    ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke();ctx.fillText(val.toFixed(0),4,y+12);}
  ctx.restore();
}
function draw(id,series){
  const cv=document.getElementById(id),dpr=devicePixelRatio||1;
  const W=cv.clientWidth,H=cv.clientHeight;cv.width=W*dpr;cv.height=H*dpr;
  const ctx=cv.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,W,H);
  series(ctx,W,H);
}
function refresh(){
  fetch('/state').then(r=>r.json()).then(s=>{
    // status + buttons
    SIM=s.sim;ATK=s.attack_active;
    document.getElementById('simBtn').textContent=SIM?'Stop live simulation':'Start live simulation';
    document.getElementById('simBtn').className=SIM?'on':'';
    document.getElementById('atkBtn').textContent=ATK?'Stop stealth attack':'Start stealth attack';
    document.getElementById('atkBtn').className=ATK?'on':'';
    const st=document.getElementById('status');
    st.textContent=ATK?'STEALTH attack running':((s.live||SIM)?'live - normal':'idle');
    st.className='badge '+(ATK?'run':'idle');
    // big detection banner (drives itself off /feedback detection)
    const det=s.detected===1;
    const bn=document.getElementById('banner');
    bn.className='banner '+(det?'alert':'ok');
    bn.querySelector('.dot').className='dot '+(det?'alert':'ok');
    bn.querySelector('.txt').innerHTML=det?'\\u26a0 ATTACK DETECTED':'\\u2713 Traffic normal';
    bn.querySelector('.src').textContent='source: '+(s.live?'ESP32 (live)':(s.sim?'simulator':'idle'));
    document.getElementById('caught').textContent=s.caught;
    document.getElementById('slipped').textContent=s.slipped;
    document.getElementById('rate').textContent=s.rate+'%';
    document.getElementById('oldc').textContent=s.old_caught;

    // panel 1: reported temp + usual band + attack shading
    draw('c1',(ctx,W,H)=>{
      const lo=14,hi=34;grid(ctx,W,H,lo,hi);
      // usual range band 22..32
      const sy=v=>H-((v-lo)/(hi-lo))*H;ctx.save();ctx.globalAlpha=.10;ctx.fillStyle='#9ca3af';
      ctx.fillRect(0,sy(32),W,sy(22)-sy(32));ctx.restore();
      shade(ctx,W,H,s.attack,'#ef4444');
      line(ctx,W,H,s.temp,'#f59e0b',[],lo,hi,false);
    });
    // panel 2: evidence lines + alarm
    draw('c2',(ctx,W,H)=>{
      grid(ctx,W,H,0,100);shade(ctx,W,H,s.attack,'#ef4444');
      // alarm level
      const sy=v=>H-(v/100)*H;ctx.save();ctx.setLineDash([6,6]);ctx.strokeStyle='#fbbf24';ctx.lineWidth=1.5;
      ctx.beginPath();ctx.moveTo(0,sy(s.alarm));ctx.lineTo(W,sy(s.alarm));ctx.stroke();ctx.restore();
      line(ctx,W,H,s.old_su,'#6b7280',[6,5],0,100,false);
      line(ctx,W,H,s.new_ev,'#34d399',[],0,100,true);
    });
  }).catch(()=>{});
}
setInterval(refresh,700);refresh();
</script></body></html>"""


if __name__ == "__main__":
    print("[*] Temporal DL-IDS on http://0.0.0.0:8080  (dashboard at /, feedback at /feedback)")
    app.run(host="0.0.0.0", port=8080, threaded=True)
