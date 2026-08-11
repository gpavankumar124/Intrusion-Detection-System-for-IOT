"""
run_ids_8090.py - run the EXISTING IDS (ids_dl.py) on port 8090, unchanged.

The identity gateway (ids_gateway.py) sits in front on port 8080 and forwards
genuine traffic here.  This launcher imports the existing Flask `app` from
ids_dl WITHOUT modifying that file at all.

Run:  python run_ids_8090.py
"""
from ids_dl import app

if __name__ == "__main__":
    print("[*] Existing IDS (ids_dl) running on http://0.0.0.0:8090  (behind the identity gateway)")
    app.run(host="0.0.0.0", port=8090, threaded=True)
