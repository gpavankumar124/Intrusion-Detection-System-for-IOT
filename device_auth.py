"""
device_auth.py - shared device-authentication logic (HMAC-SHA256).

Both the genuine sender and the auth gateway import this so they can never
disagree about the algorithm.  A message is authenticated by a signature the
device computes with a SHARED SECRET the attacker does not have:

    signature = HMAC_SHA256(SECRET, nonce + "." + body)

The `nonce` is a fresh random value per message, so a captured message cannot be
replayed (its nonce is remembered by the server).  Because this is cryptographic,
it does NOT rely on the source IP at all - IP spoofing becomes useless.

Change SECRET to your own value (and put the SAME value in the ESP firmware).
"""

import hmac
import hashlib

# The shared secret.  MUST match the ESP32 firmware's AUTH_SECRET exactly.
SECRET = b"SENTINEL-shared-device-key-change-me"


def sign(nonce: str, body: bytes) -> str:
    """Return the hex HMAC-SHA256 signature for (nonce, body)."""
    msg = nonce.encode() + b"." + body
    return hmac.new(SECRET, msg, hashlib.sha256).hexdigest()


def verify(nonce: str, body: bytes, signature: str) -> bool:
    """True iff `signature` is a valid HMAC for (nonce, body).  Constant-time."""
    if not nonce or not signature:
        return False
    expected = sign(nonce, body)
    return hmac.compare_digest(expected, signature)
