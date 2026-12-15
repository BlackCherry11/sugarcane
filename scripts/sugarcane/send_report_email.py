"""Email the monthly report (and evidence pack) after a run.

Crop type in this area is ASSUMED to be sugarcane (not yet confirmed).
    python scripts/sugarcane/send_report_email.py

Settings come from environment variables, so no password is ever stored in the repository:
  SMTP_USER      the sending account, e.g. a Gmail address
  SMTP_PASSWORD  its app password (for Gmail: https://myaccount.google.com/apppasswords)
  REPORT_TO      who gets it; several addresses separated by commas
  SMTP_HOST      default smtp.gmail.com
  SMTP_PORT      default 465 (SSL)
If SMTP_USER, SMTP_PASSWORD or REPORT_TO is missing, it says so and sends nothing, so the monthly job
still succeeds before email is set up.
Body: the plain-text summary from monthly_report.py. Attachments: the newest report PDF and evidence
pack PDF, if they exist.
"""
import os
import smtplib
import ssl
from email.message import EmailMessage

from common import PROCESSED


def newest(folder, pattern):
    files = sorted((PROCESSED / folder).glob(pattern))
    return files[-1] if files else None


def main():
    user, pw, to = (os.environ.get(k, "").strip() for k in ("SMTP_USER", "SMTP_PASSWORD", "REPORT_TO"))
    if not (user and pw and to):
        print("email not set up (SMTP_USER, SMTP_PASSWORD and REPORT_TO are needed): nothing sent")
        return False
    report, summary = newest("reports", "mahonda_report_*.pdf"), newest("reports", "mahonda_report_*.txt")
    if report is None or summary is None:
        raise SystemExit("no report to send: run monthly_report.py first")
    msg = EmailMessage()
    msg["Subject"] = f"Mahonda estate satellite report, {report.stem.rsplit('_', 1)[-1]}"
    msg["From"] = user
    msg["To"] = ", ".join(a.strip() for a in to.split(",") if a.strip())
    msg.set_content(summary.read_text())
    for f in [report, newest("evidence", "mahonda_evidence_*.pdf")]:
        if f is not None:
            msg.add_attachment(f.read_bytes(), maintype="application", subtype="pdf", filename=f.name)
    host, port = os.environ.get("SMTP_HOST", "smtp.gmail.com"), int(os.environ.get("SMTP_PORT", "465"))
    with smtplib.SMTP_SSL(host, port, context=ssl.create_default_context()) as s:
        s.login(user, pw)
        s.send_message(msg)
    print(f"sent to {len(msg['To'].split(','))} address(es)")
    return True


if __name__ == "__main__":
    main()
