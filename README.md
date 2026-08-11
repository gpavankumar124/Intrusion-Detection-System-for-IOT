# IoT Intrusion Detection System (IDS)

An IoT security research project that combines an **ESP32-based telemetry system**, machine-learning anomaly detection, temporal deep learning, adaptive attack simulation, and gateway-level security controls.

The project started with a packet-level **Isolation Forest** IDS and was extended to a **Temporal Autoencoder** to address stealth attacks whose abnormal behaviour appears gradually across multiple readings.

---

## Project Overview

The system uses an ESP32 to generate and transmit IoT telemetry such as:

- Temperature
- Humidity
- Movement
- Sound level
- Battery level
- Fuzz level
- Transmission interval

The telemetry is sent as JSON to a Flask-based IDS server.

The project contains two main detection approaches:

1. **Isolation Forest** – detects anomalies independently for each reading.
2. **Temporal Autoencoder** – evaluates a sliding window of readings and detects abnormal temporal behaviour using reconstruction error.

An adaptive controller can also select `fuzz` and `interval` values based on the detector's model score and test whether an attack can remain undetected.

---

## System Architecture

```text
                 ┌──────────────────────┐
                 │       ESP32          │
                 │                      │
                 │ Sensor/Attack Data   │
                 └──────────┬───────────┘
                            │
                         JSON POST
                            │
                            ▼
                 ┌──────────────────────┐
                 │      IDS Server      │
                 │      Flask :8080     │
                 │                      │
                 │ Temporal Autoencoder │
                 │ + Isolation Forest   │
                 └──────────┬───────────┘
                            │
                         /state
                            │
                            ▼
                 ┌──────────────────────┐
                 │   AI Controller      │
                 │                      │
                 │ Selects fuzz/interval│
                 └──────────┬───────────┘
                            │
                     /command
                            │
                            ▼
                         ESP32
```

---

## 1. ESP32 IoT Telemetry

The ESP32 connects to Wi-Fi and runs a small HTTP server.

It has two important communication paths:

### ESP32 → IDS

The ESP32 generates JSON telemetry and sends it to the IDS server:

```text
POST http://<IDS_IP>:8080/
```

Example data:

```json
{
  "device": "iot_device",
  "temperature": 27.4,
  "humidity": 62.1,
  "movement": 1,
  "sound_level": 43.2,
  "battery": 79.8,
  "fuzz": 2,
  "interval": 800,
  "phase": "stealth"
}
```

### AI Controller → ESP32

The controller sends only:

```text
fuzz
interval
```

through:

```text
GET http://<ESP32_IP>/command?fuzz=2&interval=800
```

The ESP32 updates these values and uses them while generating telemetry.

The ESP32 does **not directly send feedback to the AI controller**. The controller gets IDS feedback through the IDS server's `/state` and `/feedback` endpoints.

---

## 2. Attack Simulation

The ESP32 cycles through different behavioural phases:

```text
NORMAL
   ↓
STEALTH
   ↓
AGGRESSIVE
   ↓
RESET
   ↓
NORMAL
```

### Normal phase

Sensor readings remain around normal baseline values.

### Stealth attack

The readings gradually drift while remaining within plausible ranges.

For example, temperature can slowly increase while staying below the configured ceiling.

This represents an attack that may look normal when individual packets are inspected.

### Aggressive attack

Large changes are introduced into sensor values.

This is intended to produce obvious anomalies and demonstrate detection.

---

## 3. Initial Isolation Forest IDS

The first IDS implementation used a trained `IsolationForest` model.

The server loads:

```python
model = joblib.load("ids_model.pkl")
scaler = joblib.load("scaler.pkl")
```

Each incoming reading is scaled and passed to the model.

Isolation Forest returns:

```text
1  → normal
-1 → anomaly
```

The model also provides a decision score.

The important limitation discovered during the project was that this model primarily evaluates readings independently.

Therefore, a sequence such as:

```text
Packet 1  → normal
Packet 2  → normal
...
Packet 10 → normal
```

can still represent suspicious gradual behaviour even though no single packet is sufficiently abnormal.

This motivated the move toward temporal modelling.

---

## 4. Temporal Autoencoder IDS

The improved IDS uses a **Temporal Autoencoder**.

Instead of evaluating one reading at a time, the system stores recent readings in a sliding window.

The window size is controlled by:

```python
WINDOW
```

in `ids_common.py`.

If `WINDOW = 10`, the model evaluates:

```text
Packet 1 ... Packet 10
        ↓
    One window
        ↓
 Temporal Autoencoder
```

Then the window slides:

```text
Packet 2 ... Packet 11
```

and so on.

### How the Autoencoder works

The model is trained to learn the normal temporal behaviour of the IoT system.

During detection:

```text
Input window
     ↓
Encoder
     ↓
Latent representation
     ↓
Decoder
     ↓
Reconstructed window
```

The original and reconstructed windows are compared.

This produces a **reconstruction error**.

A low error means the sequence resembles learned normal behaviour.

A high error means the sequence is unusual and may represent an attack.

---

## 5. Anomaly Score, Evidence and Alarm

The temporal model calculates anomaly information for a **window**, not for every individual packet.

The reconstruction error is converted into an anomaly value using a sigmoid function.

The IDS then maintains cumulative **evidence**.

Conceptually:

```text
Temporal window
      ↓
Reconstruction error
      ↓
Anomaly value
      ↓
Evidence accumulation
      ↓
Alarm threshold
      ↓
Detection
```

The current implementation uses:

```python
ALARM_LEVEL = 50.0
EVIDENCE_GAIN = 7.0
ANOM_BIAS = 0.40
EVIDENCE_LEAK = 0.90
```

Evidence increases when anomalous behaviour persists and decreases when behaviour becomes calm.

The final decision is:

```python
new_alarm = 1 if evidence >= ALARM_LEVEL else 0
```

Therefore:

```text
Evidence < 50  → no alarm
Evidence ≥ 50  → alarm
```

This temporal evidence mechanism helps avoid making a decision from one isolated reading.

---

## 6. Comparison with Isolation Forest

The IDS keeps the old Isolation Forest for comparison.

For every incoming reading, the system can calculate:

- Old Isolation Forest detection
- Old Isolation Forest suspicion
- New Temporal Autoencoder evidence
- New temporal alarm

This allows the project to compare a packet-level detector against a temporal detector.

---

## 7. Adaptive AI Controller

The project also contains an adaptive controller.

It loads the trained Isolation Forest and scaler:

```python
model = joblib.load("ids_model.pkl")
scaler = joblib.load("scaler.pkl")
```

For every round it generates several candidate combinations of:

```text
fuzz
interval
```

It estimates the detector's score for each candidate and selects the candidate with the highest score, which corresponds to the most normal-looking option for the Isolation Forest.

The selected values are sent to the ESP32:

```text
AI Controller
     │
     │ fuzz + interval
     ▼
   ESP32
```

The controller then reads the IDS state through:

```text
/state
```

and checks:

```text
detected
attack_active
```

This creates an adaptive feedback loop between the controller, ESP32 and IDS.

---

## 8. Gradient-Evasion Attack

The project was further extended to study a **white-box gradient-evasion attack** against the Temporal Autoencoder.

In this scenario, the attacker is assumed to have knowledge of the trained detector.

The objective is to:

```text
Increase the effect of the attack
             +
Keep the detector's anomaly/evidence low
```

The attack uses the detector's behaviour/gradient information to determine how sensor values can be changed while remaining within plausible ranges.

This demonstrates an important limitation of ML-based IDS:

> A detector can perform well against ordinary attacks but may still be vulnerable to an attacker who knows the model and deliberately optimizes behaviour to evade it.

The experiment showed that a naive stealth attack could eventually cross the alarm threshold, while an adaptive gradient-evasion attack could keep its evidence much lower in the controlled experiment.

---

## 9. Dataset Poisoning Experiment

The project also investigates **dataset poisoning**.

The idea is that an attacker may influence the data used for IDS training by injecting carefully crafted traffic during the data-collection or retraining stage.

If such traffic is incorrectly treated as normal, it can influence the learned representation of normal behaviour.

This is different from directly editing the dataset file.

In a realistic setting, poisoning can occur indirectly through malicious traffic entering the data collection pipeline.

---

## 10. Authentication Gateway

An additional security layer was implemented using an authentication gateway.

The gateway sits in front of the IDS and verifies messages before forwarding them.

The authentication mechanism uses:

```text
HMAC-SHA256
```

with:

```text
shared secret
+
nonce
+
message body
```

The signature is conceptually:

```text
HMAC_SHA256(SECRET, nonce + "." + body)
```

The gateway checks:

1. Are the authentication headers present?
2. Is the signature valid?
3. Has the nonce already been used?

Invalid or replayed messages are blocked before reaching the IDS.

### Nonce

A nonce is a fresh value associated with a message.

A previously used nonce is rejected, providing protection against replaying an old valid message.

### Signature

The signature proves that the sender knows the shared secret.

Therefore, simply knowing or spoofing an IP address is not enough to produce a valid authenticated message.

---

## 11. Identity Gateway

A separate identity-verification gateway was also implemented.

It uses a trust-on-first-use approach:

```text
First device IP
      ↓
Trusted/enrolled source
```

If the same device ID later appears from another source IP, the gateway marks it as spoofed and blocks the message.

This provides a simple demonstration of source-identity checking.

The HMAC authentication gateway is stronger against IP spoofing because it does not rely on the source IP for authentication.

---

## 12. IDS API Endpoints

The Flask IDS provides several endpoints.

| Endpoint | Purpose |
|---|---|
| `/` | Receives ESP32 telemetry through POST and serves the dashboard through GET |
| `/state` | Returns current IDS state, evidence, attack status and statistics |
| `/feedback` | Returns the current detection flag |
| `/attack/start` | Manual/demo attack control |
| `/attack/stop` | Manual/demo attack control |
| `/sim/start` | Starts the built-in simulator |
| `/sim/stop` | Stops the built-in simulator |
| `/reset` | Resets IDS state and history |

The `/state` endpoint is particularly important for the adaptive controller because the controller requests the IDS state from it.

---

## 13. Main Technologies

- **ESP32** – IoT telemetry generation and network communication
- **Arduino/C++** – ESP32 firmware
- **Python** – IDS, controller and security gateways
- **Flask** – HTTP-based IDS server/API
- **scikit-learn** – Isolation Forest and preprocessing
- **Deep Learning / Temporal Autoencoder** – temporal anomaly detection
- **NumPy** – numerical processing
- **Joblib** – saving/loading ML models
- **CSV** – telemetry and detection logging
- **HMAC-SHA256** – message authentication
- **Wi-Fi / HTTP / JSON** – IoT communication

---

## 14. Project Learning

Through this project, I explored:

- IoT-to-server communication using ESP32
- ML-based anomaly detection
- Isolation Forest
- Limitations of packet-level detection
- Temporal modelling using sliding windows
- Autoencoder-based anomaly detection
- Reconstruction error and anomaly scoring
- Evidence accumulation and alarm thresholds
- Adaptive adversarial behaviour
- Dataset poisoning concepts
- Authentication and replay protection
- HMAC-based device authentication
- Source identity verification
- Integration of ML/DL with an IoT security pipeline

---

## 15. Current Limitations

This project is currently a **controlled prototype/research implementation**, not a production-ready IDS.

The current evaluation is primarily based on controlled ESP32-generated telemetry and simulated attack behaviour.

A full real-world deployment would require:

- Larger and more diverse IoT datasets
- Multiple physical IoT devices
- Real network traffic
- Testing across different network conditions
- More comprehensive attack datasets
- Resource and latency evaluation
- Robust key management
- Large-scale validation
- Testing against real-world attack scenarios

Real-world deployment is therefore considered a future stage of the project.

---

## 16. Future Work

Potential future improvements include:

- Testing the Temporal Autoencoder with real IoT datasets
- Evaluating LSTM, CNN, LSTM-Autoencoder and Transformer-based approaches
- Multi-device and multi-network support
- Better adversarial-attack detection
- Poisoning-resistant training
- Stronger device authentication
- Secure key management
- Edge deployment and resource optimization
- Real-world IoT network testing
- More comprehensive model evaluation

---

## Project Status

**Status: Active research/prototype**

The project has progressed from a basic packet-level Isolation Forest IDS to a temporal deep-learning approach, with additional experiments covering stealth attacks, adaptive evasion, dataset poisoning, and authentication/identity protection.

The current focus is improving the Temporal Autoencoder-based IDS and moving toward more realistic evaluation and eventual real-world deployment.
