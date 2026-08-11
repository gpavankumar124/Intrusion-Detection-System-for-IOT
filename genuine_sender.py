"""
genuine_sender.py - a LEGITIMATE device that authenticates itself.

It sends the same sensor JSON as the ESP32, but signs each message with the
shared secret (HMAC).  Use it to test/demo the auth gateway WITHOUT the ESP32:
it is accepted, while rogue_device.py (no secret) is blocked.

Run (with the auth gateway running):
    python genuine_sender.py            # until Ctrl+C
    python genuine_sender.py 15         # send 15 signed messages then stop
"""
import sys
import json
import time
import random
import secrets
import urllib.request
import urllib.error

from device_auth import sign

SERVER_IP  = "127.0.0.1"                            # gateway (same laptop)
SERVER_URL = f"http://{SERVER_IP}:8080/"
DEVICE_NAME = "military_compromised"
INTERVAL = 1.0


def reading():
    return {
        "device": DEVICE_NAME,
        "temperature": round(25 + random.uniform(-1, 2), 2),
        "humidity": round(60 + random.uniform(-2, 2), 2),
        "movement": random.randint(0, 1),
        "sound_level": round(40 + random.uniform(-2, 2), 2),
        "battery": round(80 + random.uniform(-1, 1), 2),
        "fuzz": 1, "interval": 1000, "phase": "normal",
    }


def send(body_bytes, nonce, signature):
    req = urllib.request.Request(
        SERVER_URL, data=body_bytes, method="POST",
        headers={"Content-Type": "application/json",
                 "X-Auth-Nonce": nonce, "X-Auth-Signature": signature})
    urllib.request.urlopen(req, timeout=3).read()


def main():
    max_msgs = None
    if len(sys.argv) > 1:
        try:
            max_msgs = int(sys.argv[1])
        except ValueError:
            pass

    print("=" * 70)
    print("  GENUINE DEVICE (signed)  ->  " + SERVER_URL)
    print("  every message is HMAC-signed with the shared secret")
    print("=" * 70)

    sent = 0
    warned = False
    try:
        while max_msgs is None or sent < max_msgs:
            body = json.dumps(reading()).encode()
            nonce = secrets.token_hex(8)
            signature = sign(nonce, body)
            try:
                send(body, nonce, signature)
                sent += 1
                print(f"[{sent:3d}] signed & sent  (nonce={nonce})  -> gateway should AUTHENTICATE")
            except (urllib.error.URLError, OSError):
                if not warned:
                    print(f"[!] can't reach the gateway at {SERVER_URL} - is ids_auth_gateway.py running?")
                    warned = True
            time.sleep(INTERVAL)
    except KeyboardInterrupt:
        pass
    print(f"\nsent {sent} signed messages.")


if __name__ == "__main__":
    main()
