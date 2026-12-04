# Vigil

[![CI](https://github.com/USER/vigil/actions/workflows/ci.yml/badge.svg)](https://github.com/USER/vigil/actions/workflows/ci.yml)

**On-premise, multi-modal biometric access monitoring for private facilities.**

Vigil is a modular Python system that monitors network cameras, microphones, and
thermal sensors at controlled access points, matches face and voice embeddings
against a locally managed watchlist, and raises alerts that a human guard
reviews. It runs entirely on-premise: no cloud inference, no telemetry, no
remote model calls.

It is designed for continuous server-side operation at facilities where a
checkpoint either admits a known person or records an unknown one — data
centers, armories, research labs, records rooms — and where every alert is a
candidate for human review, not an authorization decision.

Vigil combines face detection, voice embedding, thermal person detection,
polygon-based geofencing, IoU tracking, temporal confirmation, and asynchronous
alert delivery behind Protocol-defined interfaces. Individual components —
sources, analyzers, repositories, matchers, sinks — can be replaced without
touching the processing pipeline.

> **Important:** Vigil is a **monitoring aid**, not an identity verification
> authority. Every `match`, `dual`, and `perimeter` alert must be reviewed by an
> authorized human before any action is taken. Deployments must comply with
> applicable privacy, biometric, surveillance, employment, and data-protection
> laws. The watchlist database stores unencrypted facial and voice embeddings
> and must be protected accordingly — see [Storage and Persistence](#storage-and-persistence).

---

## Core Capabilities

- **Multi-camera face monitoring:** Process independent video streams
  concurrently, each on its own worker thread.
- **Dual-biometric confirmation:** At configured checkpoints, a face match does
  not alert on its own — it fires only when a matching voiceprint is heard
  within a short temporal window. Voice alone does not alert either.
- **Voice recognition:** ECAPA-TDNN embeddings, energy-based VAD, and a
  separate SQLite voice watchlist, indexable with NumPy or FAISS.
- **Thermal perimeter monitoring:** Identity-free person detection on thermal
  streams for night-time perimeter coverage, no face model required.
- **Geofencing:** Polygon-based regions of interest; alerts fire only when a
  subject's foot point is inside (or outside, for exclusion zones) a configured
  zone.
- **Network and local sources:** RTSP, HTTP, USB cameras, video files, and
  audio devices.
- **Face detection and embeddings:** InsightFace (default `buffalo_l`),
  normalized 512-dimensional embeddings.
- **Model tagging:** Every face and voice embedding records the model that
  produced it; incompatible entries are skipped at load time with a logged
  error.
- **Watchlist management:** Persistent SQLite storage for both biometrics;
  enroll, list, remove, and hot-reload without a restart.
- **Face tracking:** IoU-based association across consecutive frames.
- **Temporal confirmation:** Face matches require repeated hits before an
  alert; voice matches are combined with face matches by the dual coordinator.
- **Asynchronous alert delivery:** Bounded queue, background worker,
  non-blocking. Log, snapshot, and webhook sinks.
- **Headless operation:** Runs on servers without a display; falls back
  automatically when OpenCV cannot open a window.
- **Extensible architecture:** Protocol-based interfaces for every subsystem.

---

## System Architecture

Vigil is organized as **vertical capability packages** — each biometric
modality owns its analyzer, matcher, and pipeline end-to-end. Cross-biometric
concerns (dual confirmation, geofencing, watchlist storage, source
acquisition, alert delivery) live in their own packages, and the composition
root wires concrete implementations together.

### Processing Pipeline

```text
                  CAMERA / MIC / THERMAL INFRASTRUCTURE
                    |             |              |
                    v             v              v
              Face Camera     Microphone     Thermal Camera
                    |             |              |
                    v             v              v
              sources/camera  sources/audio  thermal/source
                    |             |              |
                    v             v              v
          ┌──────────────────┐   │      ┌────────────────────┐
          │   face/pipeline  │   │      │  thermal/pipeline  │
          │                  │   │      │                    │
          │  face/analyzer   │   │      │  thermal/detector  │
          │  face/matcher    │   │      │  (identity-free)   │
          │  face/tracking   │   │      │  IoU tracking      │
          │  policy          │   │      │  geofence          │
          └────────┬─────────┘   │      └─────────┬──────────┘
                   │             │                │
                   │      ┌──────▼───────┐        │
                   │      │ voice/       │        │
                   │      │ pipeline     │        │
                   │      │              │        │
                   │      │ voice/       │        │
                   │      │ analyzer     │        │
                   │      │ voice/matcher│        │
                   │      └──────┬───────┘        │
                   │             │                │
                   ▼             ▼                ▼
          ┌──────────────────────────────────────────┐
          │           fusion/coordinator             │
          │  (dual-biometric + geofence gating)      │
          └──────────────────────┬───────────────────┘
                                 │
                                 ▼
          ┌──────────────────────────────────────────┐
          │           alerts/dispatcher              │
          │        (bounded queue + worker)          │
          └──┬─────────────────┬─────────────────┬───┘
             │                 │                 │
             ▼                 ▼                 ▼
          Log               Snapshot           Webhook
```

### Architectural Components

| Package | Responsibility |
| --- | --- |
| `sources/` | Acquire frames and audio from independent inputs |
| `face/` | Detect faces, extract embeddings, match, track, render |
| `voice/` | Extract voice embeddings, match against the voice watchlist |
| `thermal/` | Detect person-shaped blobs on thermal streams (no identity) |
| `fusion/` | Combine face and voice evidence into a single dual alert |
| `storage/` | Persist watchlists in SQLite; provide vector indices |
| `alerts/` | Deliver confirmed events asynchronously |
| `runtime/` | Thread orchestration, lifecycle, signal handling, shutdown |
| `policy.py` (root) | Temporal confirmation and rate limiting |
| `geofence.py` (root) | Polygon ROI gating used by face and thermal pipelines |
| `interfaces.py` (root) | Protocol definitions — the cross-layer contract |
| `domain.py` (root) | Plain data types shared by every layer |
| `config.py` (root) | Typed configuration, env expansion, validation |
| `bootstrap.py` (root) | Composition root — the only file that wires concrete classes |

The pipeline is orchestrated per-modality in `vigil/face/pipeline.py`,
`vigil/voice/pipeline.py`, and `vigil/thermal/pipeline.py`. The composition
root is `vigil/bootstrap.py`. Interfaces are Protocols in
`vigil/interfaces.py`; replacing any analyzer, matcher, repository, or sink is
a one-line change in `bootstrap.py`.

---

## Deployment Model

Vigil is designed as a continuously running backend service. It does not
require a desktop session.

A typical private-facility deployment:

```text
              ┌─────────────────────────────────────────────┐
              │                 FACILITY                    │
              │                                             │
              │   [Door A]         [Door B]     [Perimeter] │
              │   cam + mic        cam + mic    thermal cam │
              │       │                │            │       │
              │       └────────┬───────┘            │       │
              │                │                    │       │
              │                ▼                    ▼       │
              │       ┌────────────────────────────────┐    │
              │       │        VIGIL SERVER            │    │
              │       │  (single host, on-premise)     │    │
              │       │                                │    │
              │       │  face model · voice model      │    │
              │       │  SQLite watchlist (face+voice) │    │
              │       │  dual coordinator · geofence   │    │
              │       └────────────┬───────────────────┘    │
              │                    │                        │
              │                    ▼                        │
              │       ┌────────────────────────────┐        │
              │       │  Guard review workstation  │        │
              │       │  (receives webhooks)       │        │
              │       └────────────────────────────┘        │
              └─────────────────────────────────────────────┘

  Nothing leaves the facility boundary.
```

The server can operate independently of any hardware physically attached to the
machine — cameras, microphones, and thermal sensors are addressed by network
URI or local device name. Credentials should be supplied through environment
variables, never checked into `config.yaml`.

---

## Requirements

- Python 3.10 or newer.
- Linux server or desktop (macOS supported; Windows untested).
- Access to supported video, audio, and thermal sources.
- `pip` and virtual-environment support.
- Sufficient CPU and memory for the configured modality mix.
- **Optional but recommended for production:** NVIDIA GPU for accelerated face
  inference.
- **Optional:** FAISS for larger watchlists.
- **Optional (required only for voice features):** a working audio device and
  the `voice` extra (`sounddevice`, `speechbrain`, `librosa`).

Dependencies are split by deployment target:

| File / extra | Use |
| --- | --- |
| `requirements-cpu.txt` | CPU-only face inference (`onnxruntime`), display support |
| `requirements-gpu.txt` | NVIDIA GPU face inference (`onnxruntime-gpu`), headless OpenCV |
| `requirements.txt` | Alias for `requirements-cpu.txt` |
| `pip install -e '.[voice]'` | Voice capture and embeddings (`sounddevice`, `speechbrain`, `librosa`) |
| `pip install -e '.[faiss]'` | FAISS vector search acceleration |
| `pyproject.toml` | Package metadata, console script, optional extras |

The base install runs face-only deployments with no additional extras. Voice
functionality requires the `voice` extra; `MicSource.start()` raises a clear
`ImportError` naming the extra if `sounddevice` is missing.

### Runtime Backends

**Face inference**

- CPU: `onnxruntime`.
- GPU: `onnxruntime-gpu` on a supported NVIDIA environment.

**Voice inference**

- CPU by default (`device: cpu` in `voice_analyzer`). GPU is supported if
  `torch` is built with CUDA and `device: cuda` is set.

**Vector search**

- NumPy: default, no extra dependency.
- FAISS: optional accelerated similarity search.

Always benchmark GPU acceleration against the complete pipeline before
deployment — inference is only one part of per-frame latency.

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd vigil
```

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the base package plus the extras you need:

```bash
python -m pip install --upgrade pip

# CPU face inference, display support
python -m pip install -e .

# GPU face inference (NVIDIA), headless OpenCV
python -m pip install -e '.[gpu]'

# Voice (face + voice deployments)
python -m pip install -e '.[voice]'

# GPU + voice
python -m pip install -e '.[gpu,voice]'

# Optional: FAISS acceleration
python -m pip install -e '.[faiss]'
```

Either flow installs the `vigil` console script. `python -m vigil` works
regardless.

Create the configuration file:

```bash
cp config.example.yaml config.yaml
```

Configure cameras, microphones, thermal sensors, checkpoints, geofences, the
watchlist location, and alert destinations before starting the service.

---

## Watchlist Management

Vigil maintains two independent watchlists in the same SQLite file:

- **Faces** — InsightFace embeddings, one row per person.
- **Voices** — ECAPA-TDNN embeddings, one row per person.

The two lists are matched by the same `id` when a checkpoint uses
dual-biometric confirmation, but they are stored and enrolled separately.
Person `person-001` may have a face embedding, a voice embedding, or both.

Each entry records the model that produced its embedding. If you change
`analyzer.model_name` or `voice_analyzer.model_name`, entries enrolled under the
old model are skipped at load time and reported in the logs. There is no
in-place re-embedding: re-enroll from your source photographs or recordings.

### Enroll a face

```bash
vigil --config config.yaml enroll \
  --id person-001 \
  --name "Jane Doe" \
  jane-front.jpg jane-profile.jpg
```

The enrollment process:

1. Loads the reference photographs.
2. Detects faces. Photos with more than one face are logged as a warning so you
   can verify the correct person is being enrolled.
3. Selects the largest usable face per image.
4. Extracts normalized face embeddings.
5. Warns if the pairwise similarity of the enrollment images is low.
6. Averages and re-normalizes into a single representative embedding.
7. Stores the entry — with the active model name and schema version — in SQLite.

If an entry with the given `--id` already exists, enrollment fails with a clear
error. Pass `--force` to deliberately replace it.

### Enroll a voice

```bash
vigil --config config.yaml enroll-voice \
  --id person-001 \
  --name "Jane Doe" \
  jane-1.wav jane-2.wav jane-3.wav
```

The voice enrollment:

1. Reads each WAV file (`librosa` loader; sample rate is resampled to
   `voice_analyzer.sample_rate` if needed).
2. Applies the same energy-based VAD used at runtime, discarding clips with no
   voice activity.
3. Rejects clips shorter than `voice_analyzer.min_duration_s`.
4. Extracts normalized 192-dimensional ECAPA embeddings.
5. Warns if the pairwise similarity of the enrollment clips is low.
6. Averages and re-normalizes into one representative embedding.
7. Stores the entry with the active voice model name.

Use the **same microphone type and acoustic environment** for enrollment that
you will use at the checkpoint. A voiceprint enrolled on a phone will not
reliably match a voiceprint captured at a door-station mic.

### List and remove

```bash
vigil --config config.yaml list           # faces
vigil --config config.yaml list-voices    # voices

vigil --config config.yaml remove person-001
vigil --config config.yaml remove-voice person-001
```

The listing shows id, name, and — in brackets — the model that produced the
embedding.

### Live watchlist updates

Vigil reloads both watchlists every `reload_interval_s` seconds. Newly enrolled
or removed entries become available without a restart. A corrupt row or an
entry produced by a different model is skipped with a logged error rather than
failing the entire reload.

---

## Camera and Audio Infrastructure

### Source types

| Source | Example | Reader |
| --- | --- | --- |
| RTSP camera | `rtsp://camera/stream` | Latest-frame, auto-reconnect |
| HTTP camera | `http://camera/video` | Latest-frame, auto-reconnect |
| USB camera | `0` | Latest-frame, auto-reconnect |
| Video file | `/data/videos/recording.mp4` | Sequential, one frame at a time |
| Microphone | `0`, `default`, `plughw:1,0` | Fixed 500 ms blocks |
| Thermal camera | `rtsp://thermal/stream` | Latest-frame, auto-reconnect |

Network sources drop frames on slow inference — the newest frame is always the
one processed. Video files are read sequentially for reproducible offline runs.

RTSP reads use TCP transport with a bounded stall timeout and reconnect
automatically. Credentials should be supplied through environment variables.

### Configure cameras

```yaml
cameras:
  - id: dc-door-east
    uri: "${EAST_DOOR_RTSP}"
    process_every_n: 2
    enabled: true

  - id: dc-door-west
    uri: "${WEST_DOOR_RTSP}"
    process_every_n: 2
    enabled: true

  - id: perimeter-north
    uri: "${NORTH_THERMAL_RTSP}"
    process_every_n: 3
    enabled: true
```

Each camera has a unique id, an independent source, an independent
frame-processing interval, and an enabled/disabled switch. Camera ids are used
to associate tracks, confirmation histories, geofence zones, and alerts with
their originating source.

### Configure microphones / checkpoints

A **checkpoint** binds a face camera to a microphone at the same physical
location. The face camera and microphone are correlated only for annotation:
the face seen at Door A can be annotated by a voice heard at Door A.

```yaml
checkpoints:
  - id: door-east
    camera_id: dc-door-east
    audio_device: "0"          # or "default", "plughw:1,0"
    correlation_window_s: 6.0  # annotation window; does not gate alerts

  - id: door-west
    camera_id: dc-door-west
    audio_device: "1"
    correlation_window_s: 6.0  # annotation window; does not gate alerts
```

- `camera_id` must reference a configured camera id.
- `audio_device` is passed to `sounddevice` (`"0"` = first device, `"default"`
  = system default, or a device name).
- `correlation_window_s` is how close, by timestamp, a matching voice or face
  must be to annotate the other modality. It never suppresses alerts.

### Add cameras on the command line

```bash
vigil run \
  --camera rtsp://camera-01/stream \
  --camera rtsp://camera-02/stream \
  --no-display
```

Ad-hoc cameras replace the configured camera list. Microphones and thermal
sources still come from `config.yaml`.

---

## Running the Service

### Start configured infrastructure

```bash
vigil --config config.yaml run
```

### Start in headless server mode

```bash
vigil --config config.yaml run --no-display
```

Headless mode is recommended for production. Even with `display: true`, the
manager falls back to headless operation automatically if no display is
available (under `systemd`, in Docker, or with `opencv-python-headless`).

### Stop the service

Send `SIGINT` (`Ctrl+C`) or `SIGTERM`. Both are handled gracefully: sources are
stopped, camera and voice worker threads are joined, and the alert dispatcher
drains its queue (up to a bounded timeout) before exit.

---

## Run Modes

| Flag pair | Effect |
|---|---|
| `--face / --no-face` | Enable or disable face recognition |
| `--voice / --no-voice` | Enable or disable voice recognition |
| `--thermal / --no-thermal` | Enable or disable thermal perimeter monitoring |

All three flags default to the corresponding `enabled:` field in `config.yaml`.
Passing a flag overrides the config for that run only.

`--thermal` / `--no-thermal` are orthogonal to face and voice. Thermal can run
with face disabled, voice disabled, or both enabled.

Disabling a modality skips loading its model entirely. Face-only mode does not
construct `SpeechBrainVoiceAnalyzer`; voice-only mode does not construct
`InsightFaceAnalyzer`. Practically, a face-only deployment runs without the
`voice` extra installed, and a voice-only deployment runs without InsightFace
or onnxruntime.

If all three are disabled, the process exits with an error because at least one
subsystem must be enabled.

```bash
# Face-only, no voice model load, no microphone access
vigil --config config.yaml run --face --no-voice --no-thermal

# Voice-only at access-control doors
vigil --config config.yaml run --no-face --voice --no-thermal

# All three
vigil --config config.yaml run --face --voice --thermal
```

---

## Configuration

The complete example configuration is in `config.example.yaml`.

Unknown keys are rejected at startup. Invalid values (negative timeouts,
out-of-range thresholds, empty detector sizes, unknown index backends, geofence
polygons with fewer than three vertices, checkpoint references to unknown
cameras) produce a clear `ConfigError` message and exit non-zero.

### Environment variable substitution

Any `${NAME}` token in `config.yaml` is replaced with the value of `NAME` at
load time. A missing variable is a fatal error. Use this for credentials,
database paths, and webhook URLs so that secrets never appear in the config
file:

```yaml
watchlist:
  db_path: "${VIGIL_DB_PATH}"

alerts:
  webhook_url: "${VIGIL_WEBHOOK_URL}"

cameras:
  - id: entrance
    uri: "${ENTRANCE_RTSP_URL}"
```

### General

| Setting | Default | Description |
| --- | --- | --- |
| `log_level` | `INFO` | Logging verbosity |
| `display` | `true` | Enable annotated video windows |
| `reload_interval_s` | `60` | Watchlist reload interval |

For server deployments, disable graphical rendering or rely on the automatic
headless fallback.

### Face analysis (`analyzer`)

| Setting | Default | Description |
| --- | --- | --- |
| `model_name` | `buffalo_l` | InsightFace model pack |
| `det_size` | `[640, 640]` | Detector input dimensions |
| `ctx_id` | `0` | GPU index; `-1` selects CPU |
| `min_det_score` | `0.6` | Minimum face detection confidence |
| `min_face_px` | `40` | Minimum accepted face dimension |

### Face matching (`matching`)

| Setting | Default | Description |
| --- | --- | --- |
| `threshold` | `0.45` | Minimum cosine similarity |
| `index` | `auto` | Backend: `auto`, `faiss`, or `numpy` |

Calibrate the face threshold against representative positive and negative
samples from your cameras. It differs between model packs.

### Voice analysis (`voice_analyzer`)

| Setting | Default | Description |
| --- | --- | --- |
| `model_name` | `speechbrain/spkrec-ecapa-voxceleb` | ECAPA-TDNN model |
| `model_dir` | `data/models/ecapa` | Local model cache |
| `device` | `cpu` | Torch device (`cpu` or `cuda`) |
| `sample_rate` | `16000` | Target sample rate |
| `min_duration_s` | `1.0` | Reject clips shorter than this |
| `max_duration_s` | `6.0` | Truncate to the last N seconds |
| `vad_energy_db` | `-35.0` | Energy threshold for voice activity |

### Voice matching (`voice_matching`)

| Setting | Default | Description |
| --- | --- | --- |
| `threshold` | `0.55` | Minimum cosine similarity |
| `index` | `auto` | Backend: `auto`, `faiss`, or `numpy` |

Voice thresholds are `[0, 1]` cosine similarity. `0.55` is a reasonable ECAPA
starting point; tune against same-speaker and cross-speaker samples from the
checkpoint microphone.

### Watchlist storage

| Setting | Default | Description |
| --- | --- | --- |
| `watchlist.db_path` | `data/watchlist.db` | Face and voice tables |
| `voice_watchlist.db_path` | `data/watchlist.db` | Voice table (same file) |

### Tracking (`tracking`)

| Setting | Default | Description |
| --- | --- | --- |
| `iou_threshold` | `0.3` | Minimum overlap for face and person association |
| `max_age` | `15` | Unmatched frames before a track expires |

### Confirmation (`confirmation`)

| Setting | Default | Description |
| --- | --- | --- |
| `window` | `5` | Recent face-match history per track |
| `min_hits` | `3` | Required face matches before a candidate |
| `cooldown_s` | `30` | Alert suppression interval per (camera, entry) |

### Checkpoints (`checkpoints`)

| Field | Default | Description |
| --- | --- | --- |
| `id` | (required) | Checkpoint identifier |
| `camera_id` | (required) | Must reference a configured camera |
| `audio_device` | `"default"` | `sounddevice` device selector |
| `correlation_window_s` | `6.0` | Cross-modal annotation window; does not gate alerts |

### Geofencing (`geofencing`)

| Field | Default | Description |
| --- | --- | --- |
| `id` | (required) | Zone identifier |
| `camera_id` | (required) | Zone applies to this camera |
| `polygon` | (required) | ≥3 vertices, normalized `[0,1]` coordinates |
| `alert_when_inside` | `true` | `true` = restriction; `false` = exclusion |

Geofence polygons are applied to the **foot point** (bottom-center) of each
detected face or person bounding box, in normalized frame coordinates. The same
zone works at any resolution.

When a camera has zones configured and the subject is outside all of them, **no
alert fires** — but the subject is still rendered on the display for the guard.

### Thermal (`thermal`)

| Setting | Default | Description |
| --- | --- | --- |
| `enabled` | `false` | Enable the thermal pipeline |
| `threshold_c` | `30.0` | Warm-body threshold (calibrated per sensor) |
| `sensor_max_c` | `40.0` | Sensor full-scale in °C (for 8-bit mapping) |
| `use_background_sub` | `true` | Combine thermal threshold with MOG2 background |
| `min_blob_px` | `400` | Reject warm blobs smaller than this |
| `max_blob_px` | `200000` | Reject warm blobs larger than this |

The default `BlobPersonDetector` is intentionally simple. It assumes the scene
is a fixed perimeter where people are warmer than ground and walls at night,
and it filters detections by aspect ratio so horizontal hot objects (exhaust
vents, heated pipes) do not generate alerts. For higher accuracy, swap in a
thermal-trained YOLO/ONNX model by implementing the `PersonDetector` Protocol
and wiring it in `bootstrap.py` — no other code changes required.

### Alert delivery (`alerts`)

| Setting | Default | Description |
| --- | --- | --- |
| `log` | `true` | Enable alert logging |
| `snapshot_dir` | `data/alerts` | Snapshot storage directory |
| `webhook_url` | `null` | Optional external webhook |

Webhook payload fields:

| Field | Type | Notes |
|---|---|---|
| `kind` | string | `"match"` \| `"voice"` \| `"perimeter"` |
| `camera_id` | string | |
| `entry_id` | string \| null | null for `perimeter` |
| `name` | string \| null | null for `perimeter` |
| `score` | float \| null | primary score (was `face_score`); null for `perimeter` |
| `corroborating_score` | float \| null | populated only when the correlator annotated the alert |
| `geofence_id` | string \| null | populated when a zone triggered |
| `timestamp` | float | Unix epoch seconds |

### Rendering (`render`)

| Setting | Default | Description |
| --- | --- | --- |
| `show_labels` | `true` | Draw name and score on confirmed matches |
| `thickness` | `2` | Rectangle line thickness |
| `show_unmatched` | `false` | Draw a thin green box on unmatched faces |

---

## Cross-Modal Corroboration

Face alerts publish immediately as `kind="match"` after geofence and cooldown
checks. Voice alerts publish immediately as `kind="voice"` when the voice
watchlist matches; voice alerts have no alert cooldown.

`AlertCorrelator` keeps recent face and voice matches per checkpoint. If a match
for the same `entry_id` appears in the other modality within
`correlation_window_s`, it annotates the published alert with
`corroborating_score`, using the other modality's score.

The correlator never suppresses an alert. A face match without a voice match
still fires as `kind="match"` and carries `corroborating_score: null`.

Corroboration is evidence strength for the reviewing guard, not an access-control
enforcement mechanism. A face-only alert at a door carries
`corroborating_score: null` and should be treated as weaker evidence than one
that also carries a voice match.

---

## Geofencing

Geofencing restricts where a subject must be for an alert to fire. This is the
mechanism for questions like "does the alert apply to the door itself, or the
corridor beyond it?" and "is this a person inside the armory, or someone
walking past it in the hallway?"

### Configuration

```yaml
geofencing:
  zones:
    - id: server-hall
      camera_id: dc-door-east
      alert_when_inside: true          # fire only inside the polygon
      polygon:
        - [0.15, 0.55]
        - [0.85, 0.55]
        - [0.85, 1.00]
        - [0.15, 1.00]

    - id: curtain-walkway
      camera_id: dc-door-west
      alert_when_inside: false         # exclusion: fire only OUTSIDE the polygon
      polygon:
        - [0.0, 0.0]
        - [1.0, 0.0]
        - [1.0, 0.30]
        - [0.0, 0.30]
```

### Semantics

- Vertices are normalized `[0,1]` frame coordinates. The same zone behaves
  identically at any resolution.
- The foot point — bottom-center of the bounding box — is the point tested.
  This is the closest approximation to "where the person is standing."
- `alert_when_inside: true` (default) fires when the foot point is inside the
  polygon. Use for **restricted areas**.
- `alert_when_inside: false` fires when the foot point is outside the polygon.
  Use for **exclusion zones** — for example, "alert if anyone is in the
  corridor *outside* the entry vestibule."
- A camera with zones configured suppresses alerts outside all its zones. The
  guard still sees the subject on the display, annotated with the offending
  face or person box.

### Calibrating polygons

Open the camera feed in the display, position a person at the boundary you want
to enforce, note their foot point in normalized coordinates, and add vertices
around it. Polygons should be **convex or simple** — the ray-casting test
handles concave shapes but not self-intersecting ones. Zones for two different
cameras are independent; the `camera_id` field scopes each polygon.

---

## Thermal Perimeter Monitoring

Thermal monitoring covers perimeters at night without invoking the face model.
It is deliberately **identity-free**: the alert says "a body was inside a
restricted zone," not "person-001 was inside a restricted zone." That is the
correct posture for perimeter security, and it means no thermal face
embeddings are produced, stored, or matched.

### How it works

1. `vigil/thermal/source.py` captures frames from a thermal-encoded stream.
2. `vigil/thermal/detector.py` combines a warm-body intensity threshold with
   an optional MOG2 background-subtraction mask, then extracts connected
   components, filters by area and aspect ratio, and emits `PersonDetection`s.
3. `vigil/thermal/pipeline.py` runs IoU tracking over the detections, checks
   each foot point against the camera's geofence zones, and — if inside a
   restricted zone and past cooldown — publishes a `kind="perimeter"` alert.

### Configuration

```yaml
thermal:
  enabled: true
  threshold_c: 30.0
  sensor_max_c: 40.0
  use_background_sub: true
  min_blob_px: 600
  max_blob_px: 150000

cameras:
  - id: perimeter-north
    uri: "${NORTH_THERMAL_RTSP}"
    process_every_n: 2

geofencing:
  zones:
    - id: perimeter-fence
      camera_id: perimeter-north
      alert_when_inside: true
      polygon:
        - [0.05, 0.45]
        - [0.95, 0.45]
        - [0.95, 0.98]
        - [0.05, 0.98]
```

A camera whose id appears in a checkpoint is treated as a face camera; every
other camera with `thermal.enabled: true` is treated as thermal. This is
determined in `bootstrap.py`; no extra flag is required.

### Calibration

`threshold_c` and `sensor_max_c` depend on the specific sensor. For 8-bit
thermal views where the full range is 0–40 °C, the default mapping is
`int(threshold_c * 255 / sensor_max_c)`. For 16-bit cameras with a documented
sensor-to-celsius mapping, adjust `sensor_max_c` to match, or replace the
mapping in `thermal/detector.py` with a direct calibration and note the change
in the file docstring.

### Alert payload

Perimeter alerts carry `match=None` and `kind="perimeter"`, plus the triggering
`geofence_id`. They render as an orange box on the thermal colormap with the
zone id overlaid. They do not appear in the face or voice watchlist.

---

## Performance and Resource Management

### Frame processing intervals

`process_every_n` controls how often a camera's frame reaches the analyzer.
Because sources drop frames when inference is slow, the effective rate also
depends on load; `process_every_n` is a floor on skipping, not a fixed
throughput target.

```yaml
cameras:
  - id: entrance
    uri: "rtsp://camera-01/stream"
    process_every_n: 2

  - id: parking
    uri: "rtsp://camera-02/stream"
    process_every_n: 4
```

Higher values reduce analysis frequency and compute cost, at the price of
increased detection latency and reduced coverage of brief appearances.

### Resource considerations

- The face model is **shared across all camera workers** and serialized by a
  lock. Adding cameras increases queueing time rather than throughput past the
  model's capacity. If you need more face throughput, run multiple Vigil
  processes on separate hosts, each with its own cameras.
- The voice model is likewise shared across all checkpoints. Voice inference
  is only triggered when a chunk of audio passes VAD, so its load is bounded by
  speech activity, not by microphone sample rate.
- Thermal detection is lightweight (no deep model) and scales almost linearly
  with camera count.
- Lower detector input dimensions reduce face inference cost.
- Headless operation avoids rendering overhead.
- FAISS improves vector search for larger watchlists (roughly above 1k
  entries); below that, NumPy is faster to load and effectively free at query
  time.

Benchmark the full pipeline — sources, inference, fusion, alerting — against
the expected camera count and resolution before deployment.

---

## Storage and Persistence

The default backend uses SQLite at `data/watchlist.db`.

The `watchlist` table stores one row per person for **faces**:

- Unique identity id
- Display name
- Normalized 512-dimensional face embedding (float32)
- JSON metadata
- Model name that produced the embedding
- Schema version
- Creation timestamp

The `voice_watchlist` table stores one row per person for **voices**:

- Unique identity id (matched to the face row by id when relevant)
- Display name
- Normalized 192-dimensional voice embedding (float32)
- JSON metadata
- Model name that produced the embedding
- Schema version
- Creation timestamp

The `data/` directory is excluded from version control by `.gitignore`. It
contains unencrypted biometric embeddings and must never be committed or
shared.

The repository layer is replaceable through the `WatchlistRepository` and
`VoiceRepository` Protocols, enabling migration to an external database without
changing the pipeline.

### Security of stored data

Vigil does **not** implement encryption at rest, encrypted database storage, or
automatic retention policies. The deployment environment must provide these.
Recommended practices:

- Restrict the database file to the service account: `chmod 600 data/watchlist.db`.
- Store `data/` on an encrypted filesystem, or use SQLCipher if at-rest
  encryption is required.
- Apply filesystem access controls and audit who can read the database.
- Implement retention and deletion outside Vigil according to your policies.
- Back up the database only to encrypted media, and purge backups when the
  corresponding identities are removed.
- Voice embeddings are biometric data in most jurisdictions; the same legal
  and organizational controls that apply to face embeddings apply to them.

---

## Alert Processing

Vigil uses an asynchronous alert dispatcher with a bounded queue and a
background worker thread.

Supported sinks:

- Application logs (`kind`-tagged: `match`, `dual`, `perimeter`).
- JPEG snapshots.
- HTTP webhook notifications.

Snapshot filename convention, with any character outside `[A-Za-z0-9._-]`
replaced by `_`:

```text
<timestamp-ms>_<camera-id>_<kind>_<entry-id-or-zone>.jpg
```

If a snapshot cannot be written (unwritable directory, disk full), the
dispatcher logs the failure rather than silently dropping the alert.

### Delivery guarantees

Alert delivery is **best-effort**.

- When the queue is full, new alerts are dropped and logged.
- On shutdown, the dispatcher drains the queue for up to five seconds before
  exiting. Alerts still queued after that are lost and the count is logged.
- There is no durable event persistence, guaranteed delivery, or automatic
  redelivery.

Production integrations should account for these limitations — for example by
consuming the webhook through a message broker that provides durability, rather
than having Vigil call a downstream service directly.

---

## Extensibility and Integration

Vigil uses a Protocol-based architecture. Each subsystem can be replaced
independently:

| Interface | Purpose |
| --- | --- |
| `FrameSource` | Camera and video acquisition |
| `AudioSource` | Microphone capture |
| `FaceAnalyzer` | Face detection and embedding extraction |
| `VoiceAnalyzer` | Voice embedding extraction |
| `PersonDetector` | Thermal or generic person detection (identity-free) |
| `WatchlistRepository` | Face watchlist persistence |
| `VoiceRepository` | Voice watchlist persistence |
| `VectorIndex` | Embedding similarity search |
| `Matcher` / `VoiceMatcher` | Watchlist comparison and reload |
| `Renderer` | Optional video annotation |
| `AlertSink` | Final alert side-effects |
| `AlertPublisher` | Non-blocking alert submission |
| `DualCoordinator` | Face+voice fusion |
| `Geofence` | Polygon ROI gating |

This design supports integration with:

- Centralized database services.
- External camera and access-control management systems.
- Message brokers.
- Monitoring and observability platforms.
- Custom alerting and notification services.

`vigil/bootstrap.py` is the composition root and the only module that wires
concrete classes to Protocols. Replacing any implementation is a one-line
change there.

---

## Project Structure

```text
vigil/
│
├── vigil/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── bootstrap.py
│   │
│   ├── domain.py                 # plain data types, no I/O
│   ├── interfaces.py             # all Protocols
│   ├── config.py                 # dataclasses, env expansion, validation
│   ├── policy.py                 # ConfirmationPolicy, Cooldown
│   ├── geofence.py               # polygon ROI policy
│   │
│   ├── face/
│   │   ├── __init__.py
│   │   ├── analyzer.py           # InsightFace
│   │   ├── matcher.py            # face watchlist matching
│   │   ├── pipeline.py           # per-camera face pipeline
│   │   ├── tracking.py           # IoU tracker
│   │   ├── renderer.py           # annotated display
│   │   └── enrollment.py         # face and voice enrollment
│   │
│   ├── voice/
│   │   ├── __init__.py
│   │   ├── analyzer.py           # ECAPA-TDNN, VAD, resampling
│   │   ├── matcher.py            # voice watchlist matching
│   │   └── pipeline.py           # per-checkpoint voice pipeline
│   │
│   ├── thermal/
│   │   ├── __init__.py
│   │   ├── source.py             # thermal frame acquisition
│   │   ├── detector.py           # blob-based person detection
│   │   └── pipeline.py           # identity-free perimeter pipeline
│   │
│   ├── fusion/
│   │   ├── __init__.py
│   │   └── coordinator.py        # dual-biometric confirmation
│   │
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── sqlite.py             # face + voice repositories
│   │   └── index.py              # NumPy / FAISS index
│   │
│   ├── sources/
│   │   ├── __init__.py
│   │   ├── camera.py             # OpenCVStreamSource, FileSource
│   │   └── audio.py              # MicSource (sounddevice)
│   │
│   ├── alerts/
│   │   ├── __init__.py
│   │   ├── dispatcher.py         # bounded queue + worker
│   │   └── sinks.py              # log, snapshot, webhook
│   │
│   └── runtime/
│       ├── __init__.py
│       └── manager.py            # threads, lifecycle, signals
│
├── tests/                        # mirrors vigil/ layout
├── data/                         # gitignored; unencrypted watchlist DB
├── config.example.yaml
├── config.yaml                   # local; gitignored
├── pyproject.toml
├── requirements.txt              # alias for requirements-cpu.txt
├── requirements-cpu.txt
├── requirements-gpu.txt
├── .gitignore
└── README.md
```

### Module responsibilities

| Module | Responsibility |
| --- | --- |
| `cli.py` | Command-line interface |
| `bootstrap.py` | Dependency composition |
| `domain.py` | Shared domain objects |
| `interfaces.py` | Component Protocols |
| `config.py` | Loading, env expansion, validation |
| `policy.py` | Temporal confirmation and cooldown |
| `geofence.py` | Polygon ROI gating |
| `face/analyzer.py` | Face detection and embedding extraction |
| `face/matcher.py` | Face watchlist matching and reload |
| `face/pipeline.py` | Per-camera orchestration (face) |
| `face/tracking.py` | IoU-based tracking |
| `face/renderer.py` | Frame annotation |
| `face/enrollment.py` | Face and voice enrollment helpers |
| `voice/analyzer.py` | VAD, resampling, ECAPA embeddings |
| `voice/matcher.py` | Voice watchlist matching and reload |
| `voice/pipeline.py` | Per-checkpoint orchestration (voice) |
| `thermal/source.py` | Thermal frame capture |
| `thermal/detector.py` | Thermal person detection |
| `thermal/pipeline.py` | Per-camera orchestration (thermal) |
| `fusion/coordinator.py` | Dual-biometric confirmation |
| `storage/sqlite.py` | Watchlist persistence, schema migration |
| `storage/index.py` | Vector search backends |
| `sources/camera.py` | Video acquisition, reconnection, file source |
| `sources/audio.py` | Microphone capture |
| `alerts/dispatcher.py` | Queue and worker |
| `alerts/sinks.py` | Log, snapshot, webhook, composite |
| `runtime/manager.py` | Threads, lifecycle, signals, shutdown |

---

## Development and Testing

Run the test suite:

```bash
pytest
```

Compile the project:

```bash
python -m compileall -q vigil tests
```

Lint and auto-fix:

```bash
ruff check --select E,F,I,UP,B --fix vigil tests
```

The suite uses mock implementations of sources, analyzers, repositories,
renderers, and alert sinks. It does **not** require `torch`, `speechbrain`,
`sounddevice`, `faiss`, or a live camera. Coverage includes:

- Face and voice pipelines, including confirmation and cooldown behavior.
- Dual-biometric coordination (face-then-voice, voice-then-face, window
  expiry, entry mismatch, cooldown suppression, deadlock regression).
- The alert dispatcher, including non-blocking shutdown with a full queue.
- Snapshot filename sanitization and write-failure handling.
- Geofence polygon containment, foot-point calculation, restricted vs
  exclusion semantics, and cross-resolution invariance.
- Thermal blob detection and perimeter alerting, including cooldown and
  `process_every_n`.
- Analyzer detection-score and face-size filters.
- Voice VAD, minimum-duration rejection, silence trimming, truncation, and
  resampling from common rates.
- Repository embedding validation, schema migration, and corrupt-row skip.
- Matcher model-compatibility filtering for both biometrics.
- Configuration parsing, environment-variable substitution, and value
  validation, including unknown-key rejection.
- Enrollment idempotency, model stamping, and multi-face warnings.
- CLI error paths for face and voice commands.
- File-based video sources (skipped if OpenCV is unavailable).

To add a slow test, mark it `@pytest.mark.slow`; the default `pytest` run
excludes the `slow` marker via `pyproject.toml`.

### Continuous Integration

Every push and pull request runs Ruff, `compileall`, and `pytest` on Ubuntu and
Windows across Python 3.10, 3.11, and 3.12. The test suite requires no
`torch`, `speechbrain`, `sounddevice`, `librosa`, or network access. CI mirrors
this by not installing the `voice` extra.

The workflow is defined in `.github/workflows/ci.yml`.

---

## Current Limitations

Vigil is an extensible monitoring foundation, not a complete distributed
surveillance platform. Known limitations:

- SQLite is intended for local deployments, not distributed multi-server
  coordination.
- Webhook delivery is best-effort; alert events are not durably queued and are
  lost if the process is killed before the queue drains.
- No built-in centralized management API, authentication, or authorization
  service is provided.
- No encryption at rest or automatic retention policies are implemented; these
  must be provided by the deployment environment.
- Changing the face or voice model requires re-enrolling every identity. Source
  photographs and recordings are not stored by Vigil.
- No shipped threshold-calibration harness for face or voice; thresholds must
  be tuned independently of this project.
- Cross-modal annotation is not a liveness or anti-spoofing guarantee. A
  photograph held to a camera and a recording played near a microphone each
  produce their own alert, and the correlator will annotate them with a high
  `corroborating_score` because their embeddings match. Annotation is evidence
  for the reviewing guard, not proof of presence.
- Thermal person detection is a heuristic (warm blob + aspect ratio). It works
  at a fixed perimeter at night; it will not work well in cluttered, varying-
  temperature scenes. Swap in a thermal-trained detector for production
  perimeter coverage if needed.
- Geofencing is a polygon containment test on the foot point. It does not
  model occlusion, crowded scenes, or multi-person disambiguation within a
  single face box.
- Camera reconnection and fault recovery depend on the source implementation.
- Multi-server coordination and distributed watchlist synchronization are not
  implemented.
- Windows deployments are untested.
- Performance depends on the selected models, hardware, camera quality,
  microphone quality, and stream configuration.

These limitations should be considered when designing production deployments.

---

## Responsible Deployment

Vigil processes sensitive biometric information, including voiceprints. The
same legal and ethical obligations that apply to face embeddings apply to voice
embeddings in most jurisdictions.

Operators are responsible for ensuring that deployment and operation comply
with applicable laws and organizational policies.

Recommended safeguards:

- Obtain appropriate authorization before enrolling individuals.
- Establish clear retention and deletion policies for face and voice
  embeddings, snapshots, and logs (see [Storage and Persistence](#storage-and-persistence)).
- Restrict access to watchlists, embeddings, snapshots, and logs.
- Secure camera and microphone credentials through environment variables and
  network encryption.
- Protect webhook endpoints.
- Audit access to biometric information.
- Require human review before acting on any `match`, `dual`, or `perimeter`
  alert.
- Evaluate system performance across relevant demographic groups and operating
  conditions, for both the face and voice models.
- Treat dual-biometric confirmation as evidence strength, not as an
  authorization decision. Door controllers should consume webhook alerts only
  through a verified review step, never directly.

Vigil alerts indicate similarity against enrolled reference data, or the
presence of a person in a monitored zone. They must never be treated as
definitive proof of identity. The system is an aid to human guards; every alert
remains a candidate for review, not an authorization.
```

---

## What changed vs. the previous README

| Section | Change |
|---|---|
| Title / tagline | "Vigil", "on-premise, multi-modal biometric access monitoring" |
| Preamble | Explicit about voice, thermal, geofencing; keeps "aid not authority" framing |
| Core Capabilities | Adds dual-biometric, voice, thermal, geofencing; keeps all existing items |
| Architecture diagram | Three parallel modalities converging on `fusion/coordinator` then `alerts/dispatcher` |
| Component table | Reorganized to vertical packages (`face/`, `voice/`, `thermal/`, `fusion/`, `storage/`, `sources/`, `alerts/`, `runtime/`) |
| Deployment model | Facility diagram showing doors + perimeter + guard workstation, nothing crossing the boundary |
| Requirements | Voice extra called out as opt-in; base install is still face-only |
| Installation | Extras matrix (`.[gpu]`, `.[voice]`, `.[gpu,voice]`, `.[faiss]`) |
| Watchlist | Split into face + voice enrollment; voice enrollment section is new |
| Camera Infrastructure | Microphones and checkpoints documented; thermal camera row added |
| Running | `vigil` console script everywhere; same signal handling |
| Configuration | Every new section documented (`voice_analyzer`, `voice_matching`, `voice_watchlist`, `checkpoints`, `geofencing`, `thermal`) |
| Cross-Modal Corroboration | New section explaining annotation, confidence, and guard-review trade-offs |
| Geofencing | New section with `alert_when_inside` semantics, foot-point rule, calibration |
| Thermal Perimeter Monitoring | New section with calibration, alert payload, identity-free emphasis |
| Performance | Adds voice-model sharing and thermal scaling notes |
| Storage | Both tables (`watchlist`, `voice_watchlist`); voice is called out as biometric data |
| Alerts | Payload fields updated for `kind`, `corroborating_score`, `geofence_id`; snapshot filename updated |
| Extensibility | Protocol table extended with `AudioSource`, `VoiceAnalyzer`, `PersonDetector`, `VoiceRepository`, `VoiceMatcher`, `AlertCorrelator`, `Geofence` |
| Project Structure | Reflects vertical-slice layout |
| Testing | Covers every new module; slow-marker guidance added |
| Limitations | Honest about dual-biometric being evidence, not proof; thermal heuristic; geofence foot-point approximation; no liveness |
| Responsible Deployment | Extended to voice biometrics; explicit "not an authorization decision" |

If the restructure commit lands with slightly different filenames than the tree above, adjust the two `Project Structure` and `Module Responsibilities` blocks to match — those are the only sections that pin to exact paths.
