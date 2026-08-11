"""
ids_auth_gateway.py - Authentication gateway (spoofing / replay defense).

Sits IN FRONT of the existing IDS (run on 8090 via run_ids_8090.py).  Every
device must send a valid signature; the gateway VERIFIES it before forwarding:

    header  X-Auth-Nonce      : fresh random value per message
    header  X-Auth-Signature  : HMAC_SHA256(SECRET, nonce + "." + body)

  * valid signature + fresh nonce  -> AUTHENTICATED -> forwarded to IDS :8090
  * missing headers                -> UNAUTHENTICATED -> blocked
  * wrong/absent secret            -> BAD SIGNATURE  -> blocked   (spoofing)
  * reused nonce                   -> REPLAY         -> blocked   (replay attack)

This does NOT rely on source IP, so IP spoofing is useless against it.  No
existing file is modified; devices still POST to :8080.

Run (start run_ids_8090.py first):
    python ids_auth_gateway.py
Dashboard (through the gateway):  http://127.0.0.1:8080/
"""
import threading
import urllib.request
import urllib.error
from collections import deque

from flask import Flask, request, Response

from device_auth import verify

IDS_BACKEND = "http://127.0.0.1:8090"

app = Flask(__name__)
lock = threading.Lock()
seen_nonces = set()          # replay protection
nonce_order = deque()        # to cap memory
stats = {"authenticated": 0, "unauthenticated": 0, "bad_signature": 0,
         "replay": 0, "forwarded": 0, "blocked": 0}


def _remember_nonce(nonce):
    seen_nonces.add(nonce)
    nonce_order.append(nonce)
    if len(nonce_order) > 20000:                 # keep memory bounded
        seen_nonces.discard(nonce_order.popleft())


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
        return {"stats": dict(stats), "nonces_seen": len(seen_nonces)}


@app.route("/", defaults={"path": ""}, methods=["GET", "POST"])
@app.route("/<path:path>", methods=["GET", "POST"])
def gateway(path):
    if request.method == "POST" and path == "":
        raw = request.get_data()
        nonce = request.headers.get("X-Auth-Nonce", "")
        sig = request.headers.get("X-Auth-Signature", "")

        if not nonce or not sig:
            with lock:
                stats["unauthenticated"] += 1; stats["blocked"] += 1
            print("[BLOCKED ] UNAUTHENTICATED - no signature (attacker has no credentials)")
            return "OK", 200
        if not verify(nonce, raw, sig):
            with lock:
                stats["bad_signature"] += 1; stats["blocked"] += 1
            print("[BLOCKED ] BAD SIGNATURE - wrong/absent secret (spoofed device)")
            return "OK", 200
        with lock:
            replay = nonce in seen_nonces
        if replay:
            with lock:
                stats["replay"] += 1; stats["blocked"] += 1
            print("[BLOCKED ] REPLAY - this nonce was already used")
            return "OK", 200

        with lock:
            _remember_nonce(nonce)
            stats["authenticated"] += 1
        ok = _forward_post(raw)
        with lock:
            if ok:
                stats["forwarded"] += 1
        print("[AUTH OK ] valid signature + fresh nonce -> forwarded to IDS")
        return "OK", 200

    # dashboard / state / feedback / GET controls -> proxy to the IDS
    return _proxy(path)


if __name__ == "__main__":
    print("=" * 76)
    print("  AUTH GATEWAY  ·  http://0.0.0.0:8080")
    print("  every device must sign its messages (HMAC-SHA256 with a shared secret)")
    print("  valid+fresh -> forwarded to IDS :8090   |   bad/absent/replayed -> BLOCKED")
    print("  start run_ids_8090.py first  ·  dashboard: http://127.0.0.1:8080/")
    print("=" * 76)
    app.run(host="0.0.0.0", port=8080, threaded=True)
