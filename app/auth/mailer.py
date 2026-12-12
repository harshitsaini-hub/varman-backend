import asyncio
import logging
import re
import smtplib
from email.message import EmailMessage

import httpx
from fastapi import HTTPException, status

from app.config import settings

logger = logging.getLogger(__name__)

BREVO_API_URL = "https://api.brevo.com/v3/smtp/email"
_SAFE_ERROR_CODE_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,40}$")


def is_brevo_configured() -> bool:
    """Check if Brevo HTTPS provider is selected and credentials are configured."""
    return (
        settings.email_provider.strip().lower() == "brevo"
        and bool(settings.brevo_api_key.strip())
        and bool(settings.email_from.strip())
    )


def is_smtp_configured() -> bool:
    """Check if SMTP credentials and host are fully configured."""
    return bool(
        settings.smtp_host.strip()
        and settings.smtp_user.strip()
        and settings.smtp_password.strip()
    )


def _build_reset_email_content(otp: str) -> tuple[str, str, str]:
    """Build subject, HTML body, and plain-text body for password reset verification emails."""
    subject = "Varman Password Reset Code"
    vault_warning = (
        "Warning: Resetting your password will make any images previously stored in "
        "your encrypted vault inaccessible, because they are encrypted with your old password."
    )
    text_content = (
        f"Your Varman password reset code is {otp}.\n\n"
        "This code expires in 10 minutes and allows up to 5 verification attempts. "
        "If you did not request a password reset, you can safely ignore this email.\n\n"
        f"{vault_warning}"
    )
    html_content = (
        "<!DOCTYPE html>"
        "<html lang=\"en\">"
        "<body style=\"margin: 0; padding: 24px 12px; background-color: #f8fafc; "
        "font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0f172a;\">"
        "<div style=\"max-width: 520px; margin: 0 auto; background-color: #ffffff; "
        "border: 1px solid #e2e8f0; border-radius: 16px; overflow: hidden;\">"
        "<div style=\"background-color: #0f172a; padding: 20px 24px;\">"
        "<span style=\"color: #10b981; font-size: 12px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;\">"
        "Varman Account Recovery"
        "</span>"
        "<h1 style=\"margin: 6px 0 0; color: #ffffff; font-size: 18px; font-weight: 700;\">"
        "Password Reset Verification"
        "</h1>"
        "</div>"
        "<div style=\"padding: 24px;\">"
        "<p style=\"margin: 0 0 16px; font-size: 14px; line-height: 1.6; color: #334155;\">"
        "Use the 6-digit verification code below to confirm your email address and reset your Varman password:"
        "</p>"
        "<div style=\"margin: 0 0 18px; padding: 16px; background-color: #f1f5f9; "
        "border: 1px solid #cbd5e1; border-radius: 12px; text-align: center;\">"
        "<span style=\"font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace; "
        "font-size: 28px; font-weight: 700; letter-spacing: 0.25em; color: #0f172a;\">"
        f"{otp}"
        "</span>"
        "</div>"
        "<p style=\"margin: 0 0 16px; font-size: 13px; line-height: 1.6; color: #475569;\">"
        f"Your Varman password reset code is <strong>{otp}</strong>. "
        "It expires in <strong>10 minutes</strong> and accepts up to <strong>5 verification attempts</strong>. "
        "If you did not request it, ignore this email."
        "</p>"
        "<div style=\"padding: 12px 14px; background-color: #fef3c7; border: 1px solid #f59e0b; "
        "border-radius: 10px; color: #92400e; font-size: 12.5px; line-height: 1.5;\">"
        "<strong>Encrypted Vault Warning:</strong> Resetting your password will make any images previously stored in your encrypted vault inaccessible, because they are encrypted with your old password."
        "</div>"
        "</div>"
        "</div>"
        "</body></html>"
    )
    return subject, html_content, text_content


def _extract_safe_brevo_error_code(resp: httpx.Response) -> str:
    """Extract only a sanitized, short error code token from Brevo's JSON error body."""
    try:
        data = resp.json()
        if isinstance(data, dict):
            code = str(data.get("code", "")).strip()
            if _SAFE_ERROR_CODE_RE.match(code):
                return code
    except Exception:
        pass
    return "unknown"


def _send_brevo(to_email: str, otp: str) -> None:
    """Send OTP password reset email via Brevo transactional email API over HTTPS.

    Never logs the API key, the OTP, or the recipient email.
    """
    subject, html_content, text_content = _build_reset_email_content(otp)
    headers = {
        "accept": "application/json",
        "content-type": "application/json",
        "api-key": settings.brevo_api_key.strip(),
    }
    payload = {
        "sender": {
            "name": "Varman",
            "email": settings.email_from.strip(),
        },
        "to": [{"email": to_email}],
        "subject": subject,
        "htmlContent": html_content,
        "textContent": text_content,
    }

    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(BREVO_API_URL, headers=headers, json=payload)
        if resp.is_success:
            logger.info("[Mailer] Password reset email sent successfully via Brevo")
            return
        brevo_code = _extract_safe_brevo_error_code(resp)
        logger.warning(
            "[Mailer] Failed to send password reset email via Brevo: status=%d code=%s",
            resp.status_code,
            brevo_code,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to send email",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("[Mailer] Failed to send password reset email via Brevo: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to send email",
        ) from exc


def _send_smtp(to_email: str, otp: str) -> None:
    """Send OTP password reset email via SMTP (SSL on port 465 or STARTTLS otherwise)."""
    smtp_host = settings.smtp_host.strip()
    smtp_port = settings.smtp_port
    smtp_user = settings.smtp_user.strip()
    smtp_password = settings.smtp_password.strip()
    smtp_from = (
        settings.smtp_from.strip()
        or settings.email_from.strip()
        or smtp_user
        or "noreply@varman.ai"
    )

    subject, html_content, text_content = _build_reset_email_content(otp)

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_from
    msg["To"] = to_email
    msg.set_content(text_content)
    msg.add_alternative(html_content, subtype="html")

    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=10) as server:
                server.login(smtp_user, smtp_password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(smtp_user, smtp_password)
                server.send_message(msg)
        logger.info("[Mailer] Password reset email sent successfully via SMTP")
    except Exception as e:
        logger.warning("[Mailer] Failed to send email via SMTP: %s", type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to send email",
        ) from e


def send_password_reset_email(to_email: str, otp: str) -> None:
    """Send a 6-digit password reset code synchronously.

    Provider choice precedence:
      1. Brevo HTTPS API if EMAIL_PROVIDER=brevo and BREVO_API_KEY and EMAIL_FROM are configured.
      2. SMTP relay if SMTP is configured (host, user, password).
      3. Otherwise:
         - If APP_ENV is production OR DEV_PRINT_OTP is not explicitly True:
           raises HTTP 503 'Email service not configured'. Never prints OTP in production.
         - If APP_ENV is not production AND DEV_PRINT_OTP is explicitly True:
           prints OTP to console for local debugging.
    """
    if is_brevo_configured():
        _send_brevo(to_email, otp)
        return

    if settings.email_provider.strip().lower() == "brevo":
        logger.warning(
            "[Mailer] EMAIL_PROVIDER=brevo is selected, but BREVO_API_KEY or EMAIL_FROM is missing."
        )

    if is_smtp_configured():
        _send_smtp(to_email, otp)
        return

    is_prod = settings.app_env.lower() == "production"
    if is_prod or not settings.dev_print_otp:
        logger.warning("[Mailer] No email provider configured. Cannot send password reset email.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Email service not configured",
        )

    # Non-production with DEV_PRINT_OTP explicitly True
    logger.info("[DEV ONLY] Password reset OTP for %s: %s", to_email, otp)


async def send_password_reset_email_async(to_email: str, otp: str) -> None:
    """Dispatch password reset email off the async event loop thread."""
    await asyncio.to_thread(send_password_reset_email, to_email, otp)
