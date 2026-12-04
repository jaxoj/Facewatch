# FaceWatch

**Server-side, multi-camera face matching and watchlist monitoring system.**

FaceWatch is a modular Python-based system designed to monitor multiple camera streams, detect and track faces, compare extracted facial embeddings against a centrally managed watchlist, and generate alerts when potential matches are detected.

It is designed primarily for continuous server-side operation, supporting network cameras, distributed video sources, and headless deployments without requiring a graphical desktop environment.

FaceWatch provides a configurable processing pipeline that combines face detection, embedding extraction, vector similarity search, object tracking, temporal confirmation, and asynchronous alert delivery.

It is built with extensibility in mind, allowing individual components to be replaced or integrated with external storage systems, camera infrastructures, event-processing platforms, and notification services.

> **Important:** FaceWatch is a biometric matching and monitoring aid, not an identity verification authority. Every potential match must be reviewed by an authorized human before any action is taken. Deployments must comply with applicable privacy, biometric, surveillance, employment, and data-protection laws. The watchlist database stores unencrypted facial embeddings and must be protected accordingly — see [Storage and Persistence](#storage-and-persistence).

---

## Core Capabilities

- **Multi-camera monitoring:** Process multiple independent video streams concurrently.
- **Network camera integration:** Support RTSP, HTTP, video files, and locally connected cameras.
- **Face detection:** Detect faces using InsightFace models.
- **Facial embeddings:** Extract normalized 512-dimensional facial representations.
- **Model tagging:** Each enrolled embedding records the model that produced it; incompatible entries are skipped at load time.
- **Watchlist management:** Maintain enrolled identities in a persistent SQLite database.
- **Vector similarity search:** Compare embeddings using NumPy or optional FAISS acceleration.
- **Face tracking:** Associate detections across consecutive frames using IoU-based tracking.
- **Temporal confirmation:** Require repeated matching results before generating an alert.
- **Asynchronous alert delivery:** Dispatch alerts without blocking camera processing.
- **Live watchlist updates:** Reload enrolled identities without restarting the monitoring service.
- **Performance controls:** Configure frame-processing intervals independently for each camera.
- **Headless operation:** Run continuously on servers without requiring a graphical interface, with automatic fallback when no display is available.
- **Extensible architecture:** Replace storage, analysis, matching, and notification components through defined interfaces.

---

## System Architecture

FaceWatch follows a modular, pipeline-oriented architecture.

Each camera operates as an independent video source while sharing the configured analysis, watchlist matching, and alert infrastructure.

### Processing Pipeline

```text
                  CAMERA INFRASTRUCTURE
                           |
              +------------+------------+
              |            |            |
           Camera 1     Camera 2     Camera N
              |            |            |
              v            v            v
          Frame Source / Acquisition Layer
              |            |            |
              +------------+------------+
                           |
                           v
                    Frame Processing
                           |
                           v
                     Face Analyzer
                    /             \
                   v               v
             Face Detection    Embeddings
                   |               |
                   +-------+-------+
                           |
                           v
                    Watchlist Matcher
                           |
                           v
                      Face Tracker
                           |
                           v
                  Confirmation Policy
                           |
                           v
                    Alert Dispatcher
                           |
              +------------+------------+
              |            |            |
              v            v            v
           Logging     Snapshots     Webhooks
```

### Architectural Components

| Component | Responsibility |
| --- | --- |
| Source | Acquire frames from independent camera streams |
| Analyzer | Detect faces and extract facial embeddings |
| Matcher | Compare embeddings against enrolled watchlist entries |
| Tracker | Maintain face tracks across video frames |
| Confirmation Policy | Validate repeated matching results over time |
| Alert Dispatcher | Deliver confirmed events asynchronously |
| Renderer | Optionally annotate and display video frames |

The processing pipeline is implemented in `facewatch/pipeline.py`.

The application composition root is `facewatch/bootstrap.py`, which constructs and connects the concrete implementations.

Interfaces are defined through Python Protocols in `facewatch/interfaces.py`, allowing individual components to be replaced without modifying the overall pipeline.

---

## Deployment Model

FaceWatch is designed as a continuously running backend service.

It does not require a dedicated desktop application or graphical interface.

A typical deployment consists of:

```text
                 NETWORK CAMERA INFRASTRUCTURE
                    |       |       |
                    v       v       v
                  RTSP    RTSP    RTSP
                    |       |       |
                    +-------+-------+
                            |
                            v
                    FACEWATCH SERVER
                            |
                  +---------+---------+
                  |                   |
                  v                   v
             Face Analysis       Watchlist DB
                  |                   |
                  +---------+---------+
                            |
                            v
                     Match Processing
                            |
                            v
                      Alert Engine
                            |
              +-------------+-------------+
              |             |             |
              v             v             v
          Monitoring    Event API     External
           Logs         / Webhooks     Systems
```

The server can operate independently of camera hardware attached directly to the machine.

Cameras are configured through their network stream addresses. Credentials should be supplied through environment variables (see [Environment Variable Substitution](#environment-variable-substitution)) rather than checked into the configuration file.

Multiple FaceWatch instances can also be deployed independently when additional processing capacity or camera isolation is required.

---

## Requirements

- Python 3.10 or newer.
- Linux server or desktop environment.
- Access to supported video sources.
- `pip` and virtual environment support.
- Sufficient CPU and memory for the configured number of streams.
- Optional NVIDIA GPU for accelerated inference.
- Optional FAISS for vector search acceleration.

Dependencies are split by deployment target:

| File | Use |
| --- | --- |
| `requirements-cpu.txt` | CPU-only inference (`onnxruntime`), with display support |
| `requirements-gpu.txt` | NVIDIA GPU inference (`onnxruntime-gpu`), headless OpenCV |
| `requirements.txt` | Alias for `requirements-cpu.txt` |
| `pyproject.toml` | Package metadata, console script, optional extras |

### Runtime Backends

**CPU execution**

Use `onnxruntime` for CPU-based inference.

**GPU execution**

Use `onnxruntime-gpu` for supported NVIDIA GPU environments.

**Vector search**

- NumPy: Default lightweight implementation.
- FAISS: Optional accelerated similarity search.

GPU acceleration should be benchmarked against the complete processing pipeline before deployment.

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd facewatch
```

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies. Choose the requirements file for your target:

```bash
python -m pip install --upgrade pip

# CPU
python -m pip install -r requirements-cpu.txt

# or GPU (NVIDIA)
python -m pip install -r requirements-gpu.txt
```

Alternatively, install the package in editable mode with the appropriate extras. This also installs the `facewatch` console script:

```bash
# CPU
python -m pip install -e .

# GPU
python -m pip install -e '.[gpu]'

# Optional FAISS acceleration
python -m pip install -e '.[faiss]'
```

Create the configuration file:

```bash
cp config.example.yaml config.yaml
```

Configure camera sources, model settings, database location, and alert destinations before starting the service.

---

## Watchlist Management

FaceWatch maintains a persistent watchlist containing enrolled identities and their corresponding facial embeddings.

Each entry records the model that produced its embedding. If you later change `analyzer.model_name`, entries enrolled under a different model are skipped at load time and reported in the logs. To switch models you must re-enroll each person under the new model.

### Enroll an identity

```bash
python -m facewatch --config config.yaml enroll \
  --id person-001 \
  --name "Jane Doe" \
  jane-front.jpg jane-profile.jpg
```

The enrollment process:

1. Loads the supplied reference photographs.
2. Detects available faces. Photos with more than one face are logged as a warning so you can verify the correct person is being enrolled.
3. Selects the largest usable face from each image.
4. Extracts normalized facial embeddings.
5. Checks pairwise similarity of the enrollment images and warns if they do not appear to show the same person clearly.
6. Combines the embeddings into a representative embedding.
7. Stores the resulting entry — including the active model name and schema version — in SQLite.

If an entry with the given `--id` already exists, enrollment fails with a clear error instead of silently overwriting it. To deliberately replace an existing entry, pass `--force`:

```bash
python -m facewatch --config config.yaml enroll \
  --id person-001 \
  --name "Jane Doe" \
  --force \
  jane-new.jpg
```

### List enrolled identities

```bash
python -m facewatch --config config.yaml list
```

The listing shows the entry id, name, and — in brackets — the model that was used to enroll it.

### Remove an identity

```bash
python -m facewatch --config config.yaml remove person-001
```

### Live watchlist updates

FaceWatch periodically reloads the watchlist database.

Newly enrolled or removed entries become available to the running monitoring process without requiring a service restart. Entries that fail to load (for example because of a corrupt row or an embedding produced by a different model) are skipped with a logged error rather than failing the whole reload.

### Re-enrolling after a model change

If you change `analyzer.model_name`, existing entries become unusable. The service will run but with those entries excluded. There is no in-place re-embedding step: the source photographs are not stored by FaceWatch. Re-enroll each affected person from your reference images using the new model.

---

## Camera Infrastructure

FaceWatch supports multiple independent camera sources.

Supported source types include:

| Source | Example | Reader |
| --- | --- | --- |
| RTSP cameras | `rtsp://camera/stream` | Latest-frame, reconnecting |
| HTTP streams | `http://camera/video` | Latest-frame, reconnecting |
| USB cameras | `0` | Latest-frame, reconnecting |
| Video files | `/data/videos/recording.mp4` | Sequential, one frame at a time |

Network sources keep only the newest frame so that a slow inference worker cannot accumulate a backlog of stale video. Video files are read sequentially, one frame at a time, which makes them suitable for offline regression tests and reproducible runs.

RTSP reads are configured for TCP transport with a bounded stall timeout, and the source will reconnect automatically after a stream loss. Credentials should be supplied through environment variables rather than embedded in the configuration file.

### Configure multiple cameras

```yaml
cameras:
  - id: entrance
    uri: "${ENTRANCE_RTSP_URL}"
    process_every_n: 2
    enabled: true

  - id: lobby
    uri: "${LOBBY_RTSP_URL}"
    process_every_n: 3
    enabled: true

  - id: parking
    uri: "${PARKING_RTSP_URL}"
    process_every_n: 2
    enabled: true
```

Each camera has:

- A unique identifier.
- An independent video source.
- An independent frame-processing interval.
- An enabled/disabled configuration.

Camera IDs are used to associate tracks, confirmation histories, and alerts with their originating sources.

### Add cameras without modifying configuration

Additional sources can be supplied through the command line:

```bash
python -m facewatch run \
  --camera rtsp://camera-01/stream \
  --camera rtsp://camera-02/stream \
  --camera rtsp://camera-03/stream \
  --no-display
```

When ad-hoc cameras are supplied, they replace the configured camera list.

---

## Running the Monitoring Service

After an editable install, the `facewatch` console script can be used in place of `python -m facewatch`.

### Start configured camera infrastructure

```bash
python -m facewatch --config config.yaml run
```

### Start in headless server mode

```bash
python -m facewatch --config config.yaml run --no-display
```

Headless mode is recommended for production servers. Even when `display: true` is set, the manager will fall back to headless operation automatically if no display is available (for example when using `opencv-python-headless` or when running under `systemd` or Docker).

### Start with specific camera sources

```bash
python -m facewatch run \
  --camera rtsp://camera-01/stream \
  --camera rtsp://camera-02/stream \
  --no-display
```

### Stop the service

Send `SIGINT` (`Ctrl+C`) or `SIGTERM`. Both are handled gracefully: camera workers are joined, sources are released, and the alert dispatcher is drained (with a bounded timeout) before exit.

---

## Configuration

The complete example configuration is available in `config.example.yaml`.

Unknown configuration keys are rejected during startup to prevent silently ignored settings. Invalid values (negative timeouts, out-of-range thresholds, empty detector sizes, unknown index backends) are rejected with a clear `ConfigError` message.

### Environment Variable Substitution

Any `${NAME}` token in the configuration file is replaced with the value of the `NAME` environment variable at load time. A missing variable is a fatal error. Use this for camera credentials, database paths, and webhook URLs so that secrets are not committed:

```yaml
watchlist:
  db_path: "${FACEWATCH_DB_PATH}"

alerts:
  webhook_url: "${FACEWATCH_WEBHOOK_URL}"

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

For server deployments, disable graphical rendering, or rely on the automatic headless fallback.

### Face Analysis

| Setting | Default | Description |
| --- | --- | --- |
| `model_name` | `buffalo_l` | InsightFace model pack |
| `det_size` | `[640, 640]` | Detector input dimensions |
| `ctx_id` | `0` | GPU index; `-1` selects CPU |
| `min_det_score` | `0.6` | Minimum face detection confidence |
| `min_face_px` | `40` | Minimum accepted face dimension |

Changing `model_name` invalidates previously enrolled embeddings. See [Re-enrolling after a model change](#re-enrolling-after-a-model-change).

### Matching

| Setting | Default | Description |
| --- | --- | --- |
| `threshold` | `0.45` | Minimum cosine similarity |
| `index` | `auto` | Search backend: `auto`, `faiss`, or `numpy` |

The similarity threshold must be calibrated using representative positive and negative samples. The correct value differs between model packs, so thresholds should be re-tuned when switching models.

### Tracking

| Setting | Default | Description |
| --- | --- | --- |
| `iou_threshold` | `0.3` | Minimum overlap for track association |
| `max_age` | `15` | Maximum unmatched frames before track expiration |

### Confirmation

| Setting | Default | Description |
| --- | --- | --- |
| `window` | `5` | Recent matching history per track |
| `min_hits` | `3` | Required matching results |
| `cooldown_s` | `30` | Alert suppression interval |

Repeated matching results reduce isolated false alerts but do not guarantee identity accuracy.

### Alert Delivery

| Setting | Default | Description |
| --- | --- | --- |
| `log` | `true` | Enable alert logging |
| `snapshot_dir` | `data/alerts` | Snapshot storage directory |
| `webhook_url` | `null` | Optional external webhook |

Webhook payloads contain:

- `camera_id`
- `entry_id`
- `name`
- `score`
- `timestamp`

### Rendering

| Setting | Default | Description |
| --- | --- | --- |
| `show_labels` | `true` | Draw name and score on confirmed matches |
| `thickness` | `2` | Rectangle line thickness |
| `show_unmatched` | `false` | Draw a thin green box on unmatched faces |

---

## Performance and Resource Management

FaceWatch is designed to support different hardware configurations, from CPU-only servers to GPU-accelerated systems.

Processing intensity can be controlled independently for each camera.

### Frame Processing Intervals

The `process_every_n` setting determines how frequently a camera frame is submitted for expensive analysis. Because sources drop frames when inference is slow, the effective processing rate also depends on load; `process_every_n` is a floor on skipping, not a fixed throughput target.

Example:

```yaml
cameras:
  - id: entrance
    uri: "rtsp://camera-01/stream"
    process_every_n: 2

  - id: parking
    uri: "rtsp://camera-02/stream"
    process_every_n: 4
```

Higher values reduce analysis frequency and computational requirements but may increase detection latency and reduce opportunities to detect brief appearances.

### Performance Considerations

- Lower detector input dimensions reduce inference cost.
- CPU and GPU inference should be benchmarked on target hardware.
- Camera processing intervals should reflect the expected movement and traffic in each scene.
- Headless operation avoids unnecessary graphical rendering.
- FAISS can improve vector search performance for larger watchlists.
- Model selection should consider both inference speed and recognition performance.
- The face model is shared across all camera workers; adding cameras increases queueing time rather than throughput past the model's capacity.

The system should be benchmarked with the expected number of cameras and actual stream resolutions before production deployment.

---

## Storage and Persistence

The default watchlist backend uses SQLite at `data/watchlist.db` by default.

Each watchlist entry stores:

- Unique identity identifier.
- Display name.
- Normalized facial embedding (512-dimensional, float32, unit length).
- JSON metadata.
- Creation timestamp.
- Model name that produced the embedding.
- Schema version.

The `data/` directory is excluded from version control by `.gitignore`. It contains unencrypted biometric embeddings and must never be committed or shared.

The repository layer is replaceable through the `WatchlistRepository` interface. This allows future integration with external database systems without changing the matching pipeline.

### Security of stored data

FaceWatch does **not** currently implement encryption at rest, encrypted database storage, or automatic retention policies. The deployment environment must provide these guarantees. Recommended practices:

- Restrict the database file to the service account: `chmod 600 data/watchlist.db`.
- Store `data/` on an encrypted filesystem, or use SQLCipher if encryption at rest is required.
- Apply filesystem access controls and audit who can read the database.
- Implement retention and deletion outside FaceWatch according to your policies.
- Back up the database only to encrypted media, and purge backups when the corresponding identities are removed.

---

## Alert Processing

FaceWatch uses an asynchronous alert dispatcher with a bounded queue and background worker.

This prevents slow disk operations and webhook requests from blocking camera processing.

Supported outputs include:

- Application logs.
- JPEG snapshots.
- HTTP webhook notifications.

Snapshots follow this naming convention, with any characters outside `[A-Za-z0-9._-]` replaced by `_`:

```text
<timestamp-milliseconds>_<camera-id>_<entry-id>.jpg
```

If a snapshot cannot be written (for example because the directory is unwritable), the dispatcher logs the failure rather than silently dropping the alert.

### Delivery Guarantees

Alert delivery is best-effort.

When the alert queue becomes full, new alerts are dropped and logged.

On shutdown, the dispatcher drains the queue for up to five seconds before exiting. Alerts still queued after that timeout are lost and the count is logged.

The current implementation does not provide durable event persistence, guaranteed delivery, or automatic redelivery.

Production integrations should account for these limitations.

---

## Extensibility and Integration

FaceWatch uses a Protocol-based architecture to separate business logic from implementation details.

Core components can be replaced independently:

| Interface | Purpose |
| --- | --- |
| `FrameSource` | Camera and video acquisition |
| `Analyzer` | Face detection and embedding extraction |
| `WatchlistRepository` | Identity and embedding persistence |
| `VectorIndex` | Embedding similarity search |
| `Renderer` | Optional video rendering |
| `AlertSink` | External event delivery |

This design allows future integrations with:

- Centralized database services.
- External camera management systems.
- Message brokers.
- Monitoring and observability platforms.
- Centralized event-processing infrastructure.
- Custom alerting and notification services.

The composition root in `bootstrap.py` is responsible for connecting concrete implementations.

---

## Project Structure

```text
facewatch/
│
├── facewatch/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── domain.py
│   ├── interfaces.py
│   ├── bootstrap.py
│   ├── sources.py
│   ├── analysis.py
│   ├── enrollment.py
│   ├── repository.py
│   ├── index.py
│   ├── matcher.py
│   ├── tracking.py
│   ├── policy.py
│   ├── pipeline.py
│   ├── render.py
│   ├── alerts.py
│   └── manager.py
│
├── tests/
├── data/                      # gitignored; contains the unencrypted watchlist DB
├── config.example.yaml
├── config.yaml                # local; gitignored
├── pyproject.toml
├── requirements.txt           # alias for requirements-cpu.txt
├── requirements-cpu.txt
├── requirements-gpu.txt
├── .gitignore
└── README.md
```

### Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `cli.py` | Command-line interface |
| `config.py` | Configuration loading, environment expansion, and validation |
| `domain.py` | Shared domain objects |
| `interfaces.py` | Component protocols |
| `bootstrap.py` | Dependency composition |
| `sources.py` | Video stream acquisition, reconnection, file source |
| `analysis.py` | Face detection and embedding extraction |
| `enrollment.py` | Identity enrollment |
| `repository.py` | Watchlist persistence and schema migration |
| `index.py` | Vector search implementations |
| `matcher.py` | Watchlist comparison, model compatibility, reload |
| `tracking.py` | Face tracking |
| `policy.py` | Temporal confirmation and cooldown |
| `pipeline.py` | Camera processing orchestration |
| `render.py` | Optional frame annotation |
| `alerts.py` | Alert dispatch and delivery |
| `manager.py` | Camera workers, lifecycle, signal handling, and shutdown |

---

## Development and Testing

Run the test suite:

```bash
pytest
```

Compile the project:

```bash
python -m compileall -q facewatch tests
```

Tests use mock implementations of sources, analyzers, repositories, renderers, and alert sinks. The suite covers:

- The processing pipeline, including confirmation and cooldown behavior.
- The alert dispatcher, including non-blocking shutdown with a full queue.
- Snapshot filename sanitization and write-failure handling.
- The analyzer's detection-score and face-size filters.
- Repository embedding validation and schema migration.
- The matcher's model-compatibility filter.
- Configuration parsing, environment-variable substitution, and value validation.
- Enrollment idempotency and model stamping.
- The CLI's error paths.
- File-based video sources (skip if OpenCV is unavailable).

Live camera infrastructure and downloaded machine-learning models are not required for the unit tests.

---

## Current Limitations

FaceWatch is an extensible monitoring foundation, not yet a complete distributed surveillance platform.

Current limitations include:

- SQLite is intended for local deployments rather than distributed multi-server coordination.
- Webhook delivery is best-effort.
- Alert events are not durably queued and are lost if the process is killed before the queue drains.
- No built-in centralized management API is provided.
- No built-in authentication or authorization service is provided.
- No encryption at rest or automatic retention policies are implemented; these must be provided by the deployment environment.
- Changing the InsightFace model requires re-enrolling every identity; source photographs are not stored by FaceWatch.
- No shipped threshold-calibration harness; thresholds must be tuned independently of this project.
- No alert review or feedback workflow; match quality cannot be improved from confirmed false positives without external tooling.
- Camera reconnection and fault-recovery behavior depend on the source implementation.
- Multi-server coordination and distributed watchlist synchronization are not implemented.
- Performance depends on the selected models, hardware, camera quality, and stream configuration.

These limitations should be considered when designing production deployments.

---

## Responsible Deployment

FaceWatch processes sensitive biometric information.

Operators are responsible for ensuring that deployment and operation comply with applicable laws and organizational policies.

Recommended safeguards include:

- Obtain appropriate authorization before enrolling individuals.
- Establish clear retention and deletion policies (see [Storage and Persistence](#storage-and-persistence)).
- Restrict access to watchlists, embeddings, snapshots, and logs.
- Secure camera credentials through environment variables and network encryption.
- Protect webhook endpoints.
- Audit access to biometric information.
- Require human review before acting on potential matches.
- Evaluate system performance across relevant demographic groups and operating conditions.

FaceWatch alerts indicate similarity against enrolled reference data. They must never be treated as definitive proof of identity.

---
```

## What changed, at a glance

| Area | Change |
| --- | --- |
| Stray `text` / `bash` / `yaml` labels | Removed from every code-fence boundary |
| Top-of-file callout | Added a sentence that the DB is unencrypted |
| Core Capabilities | Added model tagging and headless fallback |
| Requirements | Split table for `requirements-cpu.txt` / `requirements-gpu.txt` / `requirements.txt` / `pyproject.toml` |
| Installation | Both `-r` flow and `pip install -e '.[gpu]'` / `'.[faiss]'` flow, plus the `facewatch` console script |
| Enroll | `--force`, duplicate-id error, multi-face and low-similarity warnings, model stamp in the printed output |
| List | Now shows the enrolled model |
| New "Re-enrolling after a model change" subsection | Explains the model-tagging behaviour and why re-enrollment is required |
| Camera Infrastructure | Reader column (latest-frame vs sequential), RTSP TCP/timeout note, env-var credentials, `FileSource` |
| Running | `SIGINT`/`SIGTERM` handled, headless fallback documented |
| Configuration | New Environment Variable Substitution subsection, new Rendering table, model-change warning |
| Performance | Honest note that `process_every_n` is a floor, not a fixed throughput, and that the shared model serializes cameras |
| Storage | Added `model` and `schema_version` to the stored fields, `data/` gitignored, removed the implied retention/encryption promise and replaced it with an accurate "not implemented; do it at the deployment layer" section with concrete `chmod`/SQLCipher guidance |
| Alert Processing | Sanitized filename rule, loud snapshot failure, five-second drain cap with dropped count |
| Project Structure | Added `__init__.py`, `__main__.py`, `pyproject.toml`, split requirements, `.gitignore`; `data/` annotated as gitignored and sensitive |
| Module Responsibilities | Added env expansion to `config.py`, schema migration to `repository.py`, model compatibility to `matcher.py`, signal handling to `manager.py`, file source to `sources.py` |
| Development and Testing | Lists what the suite now covers |
| Limitations | Added: no encryption at rest, no re-enrollment tooling, no calibration harness, no review workflow, alert loss on kill |
| Responsible Deployment | Cross-linked to the new storage security section; clarified credentials handling |
