# Vigil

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