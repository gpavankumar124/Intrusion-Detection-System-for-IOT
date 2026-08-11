"""
ids_gateway.py - Identity-verification gateway (spoofing / rogue-device defense).

Sits IN FRONT of the existing IDS (run on port 8090 via run_ids_8090.py) and
verifies WHO is sending, not just WHAT the values are:

  * trust-on-first-use : the first source IP seen for a `device` id becomes its
    trusted origin (enrollment).
  * same `device` id from a DIFFERENT IP  -> SPOOFED  (blocked)
  * same `device` id seen from 2+ IPs     -> SPOOFED  (source conflict)

Genuine traffic is forwarded to the real IDS on :8090 (dashboard keeps working);
spoofed traffic is BLOCKED and never reaches the dashboard.

No existing file is modified.  Devices still POST to :8080 (no firmware change).

Run (start run_ids_8090.py first):
    python ids_gateway.py
Dashboard (through the gateway):  http://127.0.0.1:8080/
"""
import json
import threading
import urllib.request
import urllib.error

from flask import Flask, request, Response

IDS_BACKEND = "http://127.0.0.1:8090"

app = Flask(__name__)
lock = threading.Lock()
enrolled = {}          # device -> trusted source IP
sources = {}           # device -> set of source IPs seen
stats = {"genuine": 0, "spoofed": 0, "forwarded": 0, "blocked": 0}


def _check(device, ip):
    """Return (verdict, reason). verdict is 'GENUINE' or 'SPOOFED'."""
    with lock:
        sources.setdefault(device, set()).add(ip)
        if device not in enrolled:
            enrolled[device] = ip
            stats["genuine"] += 1
            return "GENUINE", f"enrolled '{device}' from {ip}"
        if ip == enrolled[device]:
            stats["genuine"] += 1
            return "GENUINE", f"'{device}' from trusted source {ip}"
        stats["spoofed"] += 1
        return "SPOOFED", f"'{device}' claimed from {ip}, but trusted source is {enrolled[device]}"


def _forward_post(raw):
    try:
        req = urllib.request.Request(IDS_BACKEND + "/", data=raw,
                                     headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=5).read()
        return True
    except (urllib.error.URLError, OSError):
        return False


def _proxy(path):
    url = IDS_BACKEND + "/" + path
    if request.query_string:
        url += "?" + request.query_string.decode()
    try:
        with urllib.request.urlopen(url, timeout=6) as r:
            return Response(r.read(), status=r.status, content_type=r.headers.get_content_type())
    except urllib.error.HTTPError as e:
        return Response(e.read(), status=e.code)
    except (urllib.error.URLError, OSError):
        return Response("IDS backend (run_ids_8090.py on :8090) not reachable", status=502)


@app.route("/__gwstats__")
def gwstats():
    with lock:
        return {"stats": dict(stats), "enrolled": dict(enrolled),
                "sources": {d: sorted(s) for d, s in sources.items()}}


@app.route("/", defaults={"path": ""}, methods=["GET", "POST"])
@app.route("/<path:path>", methods=["GET", "POST"])
def gateway(path):
    # Only the device telemetry POST to "/" gets the identity check.
    if request.method == "POST" and path == "":
        raw = request.get_data()
        ip = request.remote_addr
        try:
            device = json.loads(raw.decode()).get("device", "unknown")
        except Exception:
            device = "unknown"
        verdict, reason = _check(device, ip)
        if verdict == "GENUINE":
            ok = _forward_post(raw)
            if ok:
                with lock:
                    stats["forwarded"] += 1
            print(f"[GENUINE ] {reason}  -> forwarded to IDS")
            return "OK", 200
        with lock:
            stats["blocked"] += 1
        print(f"[SPOOFED ] {reason}  -> BLOCKED (never reaches the dashboard)")
        return "OK", 200      # acknowledge sender, but do NOT forward
    # Everything else (dashboard, /state, /feedback, GET controls) -> proxy to IDS.
    return _proxy(path)


if __name__ == "__main__":
    print("=" * 76)
    print("  IDENTITY GATEWAY  ·  http://0.0.0.0:8080")
    print("  verifies WHO is sending (source IP); forwards genuine -> IDS :8090")
    print("  spoofed device messages are BLOCKED before they reach the dashboard")
    print("  start run_ids_8090.py first  ·  dashboard: http://127.0.0.1:8080/")
    print("=" * 76)
    app.run(host="0.0.0.0", port=8080, threaded=True)
