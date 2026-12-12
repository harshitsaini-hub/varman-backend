# Varman Authentication & Password Reset API Specification

## 1. Overview & Security Architecture

The Varman Authentication service provides secure user identity management, credential hashing, and self-service password recovery via one-time passwords (OTP).

### Key Security & Cryptographic Safeguards

1. **HMAC-SHA256 OTP Storage:**
   - OTPs are generated using `secrets.randbelow(1000000)` formatted as a 6-digit zero-padded string.
   - Raw OTPs are **never stored in plaintext** in the database.
   - OTPs are hashed using HMAC-SHA256 keyed with the application's `JWT_SECRET`:
     $$\text{OTP\_Hash} = \text{HMAC-SHA256}(\text{key}=\text{JWT\_SECRET}, \text{msg}=\text{otp})$$
   - Verification uses constant-time comparison (`hmac.compare_digest`) to prevent timing attacks.

2. **Expiration, Attempt Lockout & Single Active Code:**
   - Every OTP expires strictly after **10 minutes** (`expires_at = created_at + 10m`).
   - A maximum of **5 failed attempts** are permitted per OTP (counted across `/verify-otp` and `/reset`). If exceeded, the record is immediately voided and subsequent submissions return `HTTP 400 Bad Request`.
   - Issuing a new OTP on `/forgot-password/request` atomically retires all previously unconsumed OTPs (`used_at`) for that user within the same transaction; if email dispatch fails and rolls back, any prior active OTP stays intact.
   - Pydantic request validation trims surrounding whitespace on submitted `otp` values and strictly enforces 6 numeric digits (`^[0-9]{6}$`, returning `HTTP 422` without echoing submitted values).

3. **Multi-Tier Rate Limiting:**
   - **Cooldown:** Minimum 60-second cooldown between successive OTP requests for the same email address (`HTTP 429`).
   - **Email Rate Limit:** Maximum 3 OTP requests per hour per email (`HTTP 429`).
   - **IP Rate Limit:** Maximum 10 OTP requests per hour per client IP (`HTTP 429`). The client IP is derived from the first value of the `X-Forwarded-For` header when present (accommodating the Hugging Face Spaces reverse proxy), falling back to the direct socket connection address.
     > [!NOTE]
     > Deriving the client IP from `X-Forwarded-For` is **only trustworthy** when the service is deployed behind a trusted reverse proxy (e.g. Hugging Face Spaces) that scrubs or overrides incoming client headers. Without a trusted proxy, clients could spoof this header.

4. **Email Delivery Providers & Precedence:**
   - **Non-Blocking Dispatch:** Email delivery runs off FastAPI's async event loop thread via `send_password_reset_email_async`.
   - **Provider Precedence:**
     1. **Brevo HTTPS API (`EMAIL_PROVIDER=brevo`):** When `EMAIL_PROVIDER=brevo` and both `BREVO_API_KEY` and `EMAIL_FROM` are set, transactional email is dispatched via HTTP POST to `https://api.brevo.com/v3/smtp/email` over TLS port 443 with a 10-second timeout.
     2. **SMTP Relay:** If Brevo is not configured but SMTP credentials (`SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD`) are present, delivery falls back to `smtplib.SMTP_SSL` (port 465) or `smtplib.SMTP` with `STARTTLS` (e.g. port 587).
     3. **Unconfigured / Development Fallback:** If neither provider is configured:
        - In production (`APP_ENV=production`) or when `DEV_PRINT_OTP` is not explicitly `True`: raises `HTTP 503 Service Unavailable` with `detail="Email service not configured"`. The OTP is **never printed or logged** in production.
        - In non-production with `DEV_PRINT_OTP=True`: prints the OTP to local console for developer debugging.
   - **Cloud Environment Constraint (Hugging Face Spaces):**
     > [!IMPORTANT]
     > Hugging Face Spaces blocks outbound TCP traffic on standard SMTP ports (`25`, `465`, `587`). Any attempt to use direct SMTP relays from Spaces containers will encounter connection timeouts (`ETIMEDOUT`). Consequently, `EMAIL_PROVIDER=brevo` (communicating over HTTPS port `443`) or another HTTPS-based transactional API must be used when deploying to Hugging Face Spaces.
   - **Failure & Rollback Behavior:**
     - If provider dispatch fails or times out, the service raises `HTTP 503 Service Unavailable` with `detail="Failed to send email"`.
     - The database transaction rolls back, guaranteeing no pending or orphaned OTP row is committed to `password_reset_otps` and preserving any previously active OTP.
     - Log events confirm delivery or record sanitized diagnostics (`status=<int> code=<safe_code>` or exception type), **strictly omitting** API keys, OTP codes, and recipient addresses.

5. **Account Enumeration Defense:**
   - Controlled via the `REVEAL_UNREGISTERED_EMAIL` configuration flag:
     - `False` (recommended for production / `.env.example`): `/forgot-password/request` returns `HTTP 200 OK` with a generic message (*"If an account exists for this email, a password reset code has been sent."*) and `/verify-otp` & `/reset` normalize errors to `HTTP 400` (*"Invalid or expired password reset code. Please request a new code."*), preventing attackers from enumerating accounts.
     - `True` (`Settings` code default unless overridden): `/forgot-password/request` returns `HTTP 404 Not Found` (*"No account found for this email. Please sign up first."*) on unknown emails, and active-OTP verification reveals remaining attempts / expiry / lockout hints while still normalizing unknown/no-active-OTP accounts to identical `HTTP 400` responses.

6. **Client-Side Encrypted Vault Impact:**
   - User encrypted image vaults use client-derived keys via PBKDF2 (600,000 iterations, SHA-256) from the user's password and persistent `vault_salt`.
   - The backend preserves the user's `vault_salt` during password resets.
   - **Warning to Users:** Because vault content is encrypted with keys derived from the old password, changing the password renders previously encrypted images in the local vault unreadable unless the user retains or restores old credentials.

---

## 2. API Endpoints

### 2.1 Register Identity

Create a new operator account and immediately receive JWT session credentials and vault salt.

- **Method:** `POST`
- **Path:** `/api/auth/register`
- **Content-Type:** `application/json`

#### Request Body
```json
{
  "email": "operator@example.com",
  "password": "strongPassword123",
  "display_name": "Agent Smith"
}
```
*Constraints:* `email` must be a valid email format. `password` must be 8–72 characters.

#### Responses

- **`201 Created`** (Success)
  ```json
  {
    "access_token": "eyJhbGciOi...",
    "token_type": "bearer",
    "vault_salt": "64_hex_character_salt...",
    "user": {
      "id": "uuid...",
      "email": "operator@example.com",
      "display_name": "Agent Smith",
      "is_active": true,
      "vault_salt": "64_hex_character_salt..."
    }
  }
  ```
- **`409 Conflict`** (Duplicate Identity)
  ```json
  {
    "detail": "Email already registered"
  }
  ```
- **`422 Unprocessable Entity`** (Validation Failure — submitted inputs are never echoed)
  ```json
  {
    "detail": "password: String should have at least 8 characters",
    "errors": [
      {
        "field": "password",
        "message": "String should have at least 8 characters"
      }
    ]
  }
  ```

---

### 2.2 Request Password Reset OTP

Initiates password recovery by generating and emailing a 6-digit OTP and retiring any prior unused OTPs for that user.

- **Method:** `POST`
- **Paths:** `/api/auth/forgot-password/request` (alias `/api/auth/forgot-password`)
- **Content-Type:** `application/json`

#### Request Body
```json
{
  "email": "operator@example.com"
}
```

#### Responses

- **`200 OK`** (OTP Generated & Sent)
  - When registered (`REVEAL_UNREGISTERED_EMAIL=True`):
    ```json
    {
      "message": "Password reset code sent successfully. Please check your inbox."
    }
    ```
  - When `REVEAL_UNREGISTERED_EMAIL=False` (uniform response):
    ```json
    {
      "message": "If an account exists for this email, a password reset code has been sent."
    }
    ```
- **`404 Not Found`** (Only when `REVEAL_UNREGISTERED_EMAIL=True`)
  ```json
  {
    "detail": "No account found for this email. Please sign up first."
  }
  ```
- **`429 Too Many Requests`** (Rate Limit Exceeded)
  - Cooldown:
    ```json
    {
      "detail": "Please wait 60 seconds before requesting another reset code."
    }
    ```
  - Hourly Email Limit:
    ```json
    {
      "detail": "Too many password reset requests for this email. Please try again later."
    }
    ```
  - Hourly IP Limit:
    ```json
    {
      "detail": "Too many requests from this network. Please try again later."
    }
    ```
- **`503 Service Unavailable`** (Email Provider Unconfigured or Delivery Failure)
  - Unconfigured in production (`APP_ENV=production` or `DEV_PRINT_OTP=False`):
    ```json
    {
      "detail": "Email service not configured"
    }
    ```
  - Provider rejection / network timeout:
    ```json
    {
      "detail": "Failed to send email"
    }
    ```

---

### 2.3 Verify Recovery OTP

Validates a 6-digit OTP without consuming it so the frontend can verify email possession before accepting a new password.

- **Method:** `POST`
- **Path:** `/api/auth/forgot-password/verify-otp`
- **Content-Type:** `application/json`

#### Request Body
```json
{
  "email": "operator@example.com",
  "otp": "481029"
}
```
*Constraints:* `otp` is trimmed of surrounding whitespace and must match `^[0-9]{6}$`.

#### Responses

- **`200 OK`** (Code Validated — remains unconsumed until password reset)
  ```json
  {
    "message": "Verification code confirmed successfully."
  }
  ```
- **`400 Bad Request`** (Invalid / Expired / Locked / Missing OTP)
  - Normalized error (`REVEAL_UNREGISTERED_EMAIL=False`, unknown email, or no active OTP):
    ```json
    {
      "detail": "Invalid or expired password reset code. Please request a new code."
    }
    ```
  - Detailed errors (`REVEAL_UNREGISTERED_EMAIL=True` when an active OTP record exists):
    - `"Invalid password reset code. {remaining} attempt(s) remaining."`
    - `"Password reset code has expired. Please request a new code."`
    - `"Too many failed attempts. This code has been invalidated. Please request a new code."`
- **`422 Unprocessable Entity`** (Schema / Formatting Error)
  ```json
  {
    "detail": "otp: String should match pattern '^[0-9]{6}$'",
    "errors": [
      {
        "field": "otp",
        "message": "String should match pattern '^[0-9]{6}$'"
      }
    ]
  }
  ```

---

### 2.4 Reset Password with OTP

Validates the 6-digit OTP, updates the account password hash, and marks open OTPs for the account as used.

- **Method:** `POST`
- **Path:** `/api/auth/forgot-password/reset`
- **Content-Type:** `application/json`

#### Request Body
```json
{
  "email": "operator@example.com",
  "otp": "481029",
  "new_password": "newSecurePassword456"
}
```
*Constraints:* `otp` must match `^[0-9]{6}$`. `new_password` must be 8–72 characters.

#### Responses

- **`200 OK`** (Password Successfully Reset)
  ```json
  {
    "message": "Password has been reset successfully. You can now log in with your new password."
  }
  ```
- **`400 Bad Request`** (Same invalid/expired/locked/normalized OTP responses as `2.3 Verify Recovery OTP`)
- **`422 Unprocessable Entity`** (Schema / Formatting Error for `email`, `otp`, or `new_password`)

---

## 3. Environment Configuration Reference

| Environment Variable | Type | Default | Description |
|---|---|---|---|
| `EMAIL_PROVIDER` | `str` | `""` | Selected email provider (`"brevo"` or `"smtp"`). Set to `"brevo"` for HTTPS email on Hugging Face Spaces. |
| `BREVO_API_KEY` | `str` | `""` | Brevo API key for transactional email endpoint. |
| `EMAIL_FROM` | `str` | `""` | Verified sender email address for Brevo API / SMTP fallback. |
| `SMTP_HOST` | `str` | `"smtp.gmail.com"` | Hostname of SMTP relay (e.g. `smtp.sendgrid.net`, `smtp.gmail.com`). |
| `SMTP_PORT` | `int` | `587` | Port for SMTP service (`587` for STARTTLS, `465` for SSL). |
| `SMTP_USER` | `str` | `""` | SMTP authentication username. |
| `SMTP_PASSWORD` | `str` | `""` | SMTP authentication password / app key. |
| `SMTP_FROM` | `str` | `""` | Sender address visible on outgoing emails. Note: `SMTP_FROM` should equal `SMTP_USER` (Gmail and other authenticated relays override other From addresses). |
| `APP_ENV` | `str` | `production` | Deployment environment (`production` or `development`). |
| `DEV_PRINT_OTP` | `bool` | `False` | When `True`, prints OTP to server console (non-production only). |
| `REVEAL_UNREGISTERED_EMAIL`| `bool` | `True` (`False` in `.env.example`) | When `False`, suppresses unregistered-email `404`s and detailed OTP failure hints. |

