---
title: Varman Backend
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
---

# Varman: Adversarial Facial Privacy Engine (v4.0)

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.6-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: Released](https://img.shields.io/badge/Release-v4.0.1-emerald.svg)](docs/VARMAN_4.0_RELEASE_AND_CLOSURE_REPORT.md)

**Varman** is an open-source facial privacy engine designed to raise the computational cost of unauthorized facial recognition, automated scraping, and deepfake misuse—without turning the service itself into a biometric database.

- **Backend Repository:** `https://github.com/harshitsaini-hub/varman-backend`
- **Frontend Repository:** `https://github.com/harshitsaini-hub/Varman-frontend`
- **Live Web Client:** `https://varman-frontend.vercel.app`

---

## 1. Project Objective

Personal portraits uploaded to public platforms are routinely scraped to index identities or generate unauthorized deepfakes. Varman addresses this with two core commitments:

1. **Practical Computational Friction:** Apply targeted spatial-frequency and adversarial perturbations to facial regions so automated face recognition and alignment pipelines suffer degraded match rates while photos remain visually usable to humans.
2. **Zero-Retention Privacy:** Unperturbed original photos are deleted from server disk (`os.remove`) as soon as protection completes, fails, times out, or is cancelled. Protected outputs can be sealed client-side with **AES-256-GCM** keys derived strictly inside the user's browser, replacing plaintext server files with encrypted blobs.

> [!NOTE]
> **Research & Release Status:** The exploratory research and tuning phase is **closed** (v4.0.0 released Nov 10, 2026; maintenance updates on `main` as v4.0.1). Full benchmark reconciliations and operational reports are archived in [`docs/`](docs/).

---

## 2. Protection Modes & Capabilities

Varman serves two distinct execution paths depending on server hardware (advertised live at `GET /api/capabilities`):

| Feature | Fast Mode (CPU Default) | Hard Mode — Preset `F5` (CUDA GPU) |
| :--- | :--- | :--- |
| **Target Hardware** | Standard CPU (ONNX Runtime + OpenCV) | Dedicated NVIDIA CUDA GPU ($\ge 4\text{ GB}$ VRAM) |
| **Algorithm** | YuNet 5-point landmark micro-warp + Y-channel $8\times 8$ DCT perturbation + adaptive SSIM guardrail | 25-step paste-aware EOT-PGD over dual surrogates (ArcFace + FaceNet), STE 8-bit rounding, DiffJPEG ($Q \in [50, 95]$), feathered $1.15\times$ mask ($48\times 57$ px) |
| **Presets** | `Light` (SSIM $\ge 0.95$), `Balanced` ($\ge 0.92$), `Aggressive` ($\ge 0.90$) | `F5` ($\varepsilon = 8/255$, $\alpha = (8/255)/7$, $\mu = 0.90$, $w_{\text{fn}} = 1.0$) |
| **Typical Latency** | ~0.70 – 1.32 s per image | ~2.11 s per pair (measured on local CUDA GPU) |
| **Benchmark Scope** | Measured for visual SSIM and JPEG Y-channel persistence; **not** benchmarked for LFW evasion | Empirically benchmarked on 150 LFW genuine pairs under real JPEG Q50 at 1% FAR |
| **CPU Server Gating** | Always available | Returns `HTTP 409 Conflict` unless `allow_cpu_fallback=true` consent is supplied |

### What Varman Does NOT Claim
- **Not 100% Evasion ("Bulletproof"):** Protection is mathematically bounded. Under real JPEG compression (Q50, 1% FAR), production Hard Mode (`F5`) achieves **43.97%** 4-model mean evasion (**37.47%** on unseen held-out models).
- **Not Imperceptible Under Close Zoom:** Adversarial micro-texture grain can be visible on scrutiny (10-sample human review of `F5`: 5 *slight*, 5 *clear*; 1.50/2.00 mean conspicuity).
- **Not Tested Against Commercial Cloud APIs or Aggressive Resizing:** Evaluation used 4 CNN models on LFW ($250\times 250$ px) under baseline JPEG compression. No tests were conducted against AWS Rekognition, Azure Face, Face++, external detectors (MTCNN/RetinaFace), AVIF/WebP/video codecs, or adaptive attackers. Downscaling below $112\times 112$ px or extreme yaw ($>45^\circ$) degrades protection.

---

## 3. Verified Benchmarks & Test Evidence

### Hard Mode (`F5`) Production vs. Research Parity (150 LFW Pairs @ JPEG Q50, 1% FAR)
Cosine similarity $\text{sim}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2} \in [-1, 1]$ calibrated against $N = 1{,}500$ impostor pairs at 1.0% FAR (unprotected control flipped $\le 0.35\%$ across Q50–Q95):

| Model | Role | 1% FAR $\tau$ | Production Flip Rate | Research F5 Reference | Post-Protection Match Rate | Parity $\Delta$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FaceNet (Inception-ResNet-v1)** | Surrogate | `0.3754` | **65.73%** (`94/143`) | 67.83% (`97/143`) | 34.27% | $-2.10\%$ |
| **ArcFace (`w600k_r50`)** | Surrogate | `0.1476` | **35.21%** (`50/142`) | 36.62% (`52/142`) | 64.79% | $-1.41\%$ |
| **SFace (OpenCV Zoo)** | Held-Out | `0.2920` | **39.72%** (`56/141`) | 41.84% (`59/141`) | 60.28% | $-2.12\%$ |
| **MobileFaceNet (ONNX)** | Held-Out | `0.1688` | **35.21%** (`50/142`) | 36.62% (`52/142`) | 64.79% | $-1.41\%$ |
| **4-Model Mean** | All 4 Models | — | **43.97%** | **45.73%** | **56.03%** | **$-1.76\%$** |
| **Held-Out Mean** | Unseen Models | — | **37.47%** | **39.23%** | **62.53%** | **$-1.76\%$** |

- **LFW Quality & Speed:** Whole-image SSIM **0.9733**, 1.2× Face SSIM **0.9010**, CUDA latency **2.11 s/pair**.
- **Deterministic Parity (`test_f5_research_reconciliation.py`):** Cosine similarity **0.999981** ($\ge 0.999$), mean pixel delta **0.00168** ($\le 0.005$), max pixel delta **0.0268** ($\le 0.05$).
- **CUDA VRAM Profile:** 278.4 MB allocated (296.0 MB reserved) for static weights; peaks at 552.0 MB allocated (666.0 MB reserved) for $2000\times 2000$ context crops.
- **Queue & Resilience:** Bounded to **1 active worker** (`asyncio.Semaphore(1)`) and **max 5 pending jobs**; verified across 1–100 concurrent clients (`HTTP 429` with `Retry-After: 30` on overflow), cooperative in-flight cancellation, and startup recovery of interrupted jobs.

### Multi-Generation Reference Summary

| Generation | Era | Pipeline | Outcome / Evasion (1% FAR, JPEG) |
| :--- | :--- | :--- | :--- |
| **AMOR 1.0** | May–Jun 2026 | Full-canvas $512\times 512$ PGD, Caffe detector | `0.00%` (historical baseline) |
| **Varman 2.0** | Jun–Oct 2026 | CPU heuristic noise, Y-DCT, SSIM guard | `~0.0%` evasion (no adversarial surrogate evasion) |
| **Varman 3.0 / 4.0** | Oct–Dec 2026 | Paste-aware $112\times 112$ EOT-PGD, DiffJPEG, elliptical composite + Fast CPU fallback | **F0:** 36–42% · **F5:** 43.97% (prod) / 45.73% (research) · **F1:** 50–56% |

---

## 4. Setup & Running Instructions

### Prerequisites
- **Python:** 3.11 (`>=3.11,<3.12`)
- **Database:** SQLite (default, zero setup), MySQL 8+, or PostgreSQL 15+
- **Optional GPU:** NVIDIA CUDA 12.1+ driver & PyTorch CUDA build (only required for Hard Mode `F5`; CPU-only Fast Mode works out of the box)

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/harshitsaini-hub/varman-backend.git
cd varman-backend

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

For **Hard Mode (Server GPU)**, install CUDA-enabled PyTorch before or over `requirements.txt` and ensure surrogate weights are present (e.g., `~/.cache/varman/arcface_r50_backbone.pth`):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. Configure Environment (`.env`)

Copy `.env.example` to `.env` in `Varman-backend/` (`app/config.py` resolves `.env` relative to the backend root directory):

```bash
cp .env.example .env
```

Key settings in `.env`:

| Variable | Purpose | Example / Notes |
| :--- | :--- | :--- |
| `JWT_SECRET` | Signs JWTs and keys OTP HMAC-SHA256 hashes | Set a long random secret before production |
| `DATABASE_URL` | Async SQLAlchemy connection string | `sqlite+aiosqlite:///./varman.db`, `mysql+aiomysql://user:pass@localhost:3306/varman_db`, or `postgresql+asyncpg://...` |
| `STORAGE_DIR` | Directory for temporary uploads & sealed vaults | `./storage` |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000` |
| `DEVICE` | Runtime compute mode | `cpu` or `cuda` |
| `EMAIL_PROVIDER` | Password-reset email transport | `brevo` (HTTPS port 443 — required on Hugging Face Spaces) or `smtp` |
| `BREVO_API_KEY` / `EMAIL_FROM` | Brevo transactional API credentials | Required when `EMAIL_PROVIDER=brevo` |
| `REVEAL_UNREGISTERED_EMAIL` | Anti-enumeration flag on forgot-password | `false` in production (Dockerfile default), `true` for local testing |
| `VARMAN_ADMIN_EMAIL` / `VARMAN_ADMIN_PASSWORD` | Optional startup operator seeding | Leave blank if users self-register via `/api/auth/register` |

### 3. Start the Backend Server

Always run with **`--workers 1`** so the single-process `asyncio.Semaphore(1)` bounded protection queue and in-memory cancellation events stay consistent:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

- Interactive Swagger API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### 4. Run Automated Tests & Hygiene Checks

Tests run against an isolated in-memory SQLite database (`tests/conftest.py`):

```bash
# Run full test suite (82 tests collected across auth, images, queue, cancellation, consent, engine)
pytest -q

# Run repository secret & credential hygiene check (required before any push)
pytest tests/test_repo_hygiene.py -q
```

---

## 5. API Overview & Privacy Architecture

### Core Endpoints

| Group | Endpoint | Description |
| :--- | :--- | :--- |
| **System** | `GET /`, `GET /health`, `GET /api/capabilities` | Liveness and cached GPU/CPU mode capabilities (`modes_supported`, `presets`, `max_queue_depth`) |
| **Auth** | `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`, `DELETE /api/auth/terminate-account` | Normalized lowercase email auth, off-event-loop bcrypt (`asyncio.to_thread`), JWT issuance, vault salt, full account wipe |
| **Recovery** | `POST /api/auth/forgot-password/request`, `/verify-otp`, `/reset` | Rate-limited (60s cooldown, 3/email/hr, 10/IP/hr), constant-time HMAC-SHA256 OTP check with 5-attempt lockout |
| **Images** | `POST /api/images/protect`, `GET /api/images/status/{id}`, `POST /api/images/cancel/{id}`, `GET /api/images/list`, `GET /api/images/download/{id}`, `POST /api/images/{id}/vault`, `DELETE /api/images/{id}`, `DELETE /api/images/purge-all` | Bounded async protection queue, cooperative PGD cancellation, zero-knowledge vault sealing, user-scoped cleanup |
| **Analytics** | `GET /api/analytics/summary` | Per-user processed counts, SSIM/PSNR averages, processing duration, and storage stats |

### Privacy & Security Guarantees
- **Original Photo Auto-Deletion:** Uploaded originals are validated via extension allow-list (`.jpg`, `.jpeg`, `.png`, `.webp`), Pillow `Image.verify()`, 15 MB cap, and 4,096 px / 16.7 MP bounds (`app/uploads.py`), then immediately deleted (`os.remove` + `original_path = None`) upon completion, failure, timeout, or cancellation (`app/routes/images.py`).
- **Zero-Knowledge Vault Sealing:** The frontend derives an AES-256-GCM key locally using PBKDF2 (600,000 SHA-256 iterations) + `vault_salt`, encrypts the protected output in-browser, and uploads the ciphertext to `POST /api/images/{id}/vault`, which deletes the server's plaintext PNG copy. *(Note: Resetting a forgotten password changes the derived key, making previously sealed vault files unreadable unless the old password is known.)*
- **Anti-Enumeration:** Unauthorized image status/download/cancel/delete lookups return `HTTP 404` instead of `403`. Never commit `.env`, `*.db`, password hashes, API keys, or personal emails (enforced by `tests/test_repo_hygiene.py` and [`docs/SECURITY_AND_PRIVACY_RULES.md`](docs/SECURITY_AND_PRIVACY_RULES.md)).

---

## 6. Repository Structure & Documentation

```text
Varman-backend/
├── app/
│   ├── auth/                # OAuth2/JWT auth, normalized email lookup, Brevo/SMTP OTP mailer
│   ├── models/              # User, ProtectedImage, PasswordResetOTP SQLAlchemy 2.0 models
│   ├── protection/          # Fast Mode (YuNet + Y-DCT) & Hard Mode (PasteAwareProtectionEngine)
│   ├── routes/              # Image queue/vault/cancellation & analytics endpoints
│   ├── config.py            # CWD-independent Pydantic settings loader
│   ├── database.py          # Async SQLAlchemy engine (SQLite / MySQL / PostgreSQL) & startup seeding
│   ├── main.py              # FastAPI app factory, lifespan recovery, validation handlers
│   └── uploads.py           # Streamed upload validation & decompression-bomb guards
├── benchmarks/              # Evaluation harnesses & saved JSON/CSV benchmark results
├── docs/                    # Architecture, security, operations, and release reports
├── tests/                   # Automated pytest suite (82 tests)
├── Dockerfile               # CPU-only production container definition
├── .env.example             # Environment variable template
└── requirements.txt         # Python dependencies
```

### Key Reference Documents
- **Release & Parity Report:** [`docs/VARMAN_4.0_RELEASE_AND_CLOSURE_REPORT.md`](docs/VARMAN_4.0_RELEASE_AND_CLOSURE_REPORT.md)
- **Research Closure & Limitations:** [`docs/VARMAN_RESEARCH_CLOSURE_AND_LIMITATIONS.md`](docs/VARMAN_RESEARCH_CLOSURE_AND_LIMITATIONS.md)
- **Operations & Deployment Runbook:** [`docs/VARMAN_RUNBOOK_AND_OPERATIONS.md`](docs/VARMAN_RUNBOOK_AND_OPERATIONS.md)
- **Load & Failure-Injection Report:** [`docs/VARMAN_LOAD_AND_FAILURE_INJECTION_REPORT.md`](docs/VARMAN_LOAD_AND_FAILURE_INJECTION_REPORT.md)
- **Security & Privacy Architecture Review:** [`docs/VARMAN_SECURITY_AND_PRIVACY_REVIEW.md`](docs/VARMAN_SECURITY_AND_PRIVACY_REVIEW.md)
- **Forgot-Password API Spec:** [`docs/FORGOT_PASSWORD_API.md`](docs/FORGOT_PASSWORD_API.md)
- **Contributor Security Rules:** [`docs/SECURITY_AND_PRIVACY_RULES.md`](docs/SECURITY_AND_PRIVACY_RULES.md)
- **Full Research Monograph (PDF):** [`docs/Varman_Research_History.pdf`](docs/Varman_Research_History.pdf)
