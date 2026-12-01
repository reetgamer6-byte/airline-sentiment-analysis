"""Streamlit interface for Airline Customer Sentiment Analysis."""

import base64
import hmac
import json
import os
import re
import smtplib
from datetime import date, datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import joblib
import pandas as pd
import streamlit as st
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

from train import (CONFUSION_MATRIX_PATH, DATA_PATH, METRICS_PATH, MODEL_PATH,
                   VECTORIZER_PATH, clean_and_tokenize, ensure_nltk_resources,
                   get_stop_words, main as train_model)

st.set_page_config(
    page_title="Airline Sentiment Analysis",
    page_icon="✈️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "data" / "airline_feedback_records.xlsx"
HERO_IMAGE_PATH = BASE_DIR / "assets" / "airline-hero.png"

AIRLINES = ["Auto-detect from feedback", "Air India", "IndiGo", "Akasa Air", "SpiceJet", "Air India Express", "Vistara", "AirAsia India", "Emirates", "Qatar Airways", "Singapore Airlines", "British Airways", "Lufthansa", "Other Airline"]
AIRLINE_ALIASES = {"air india": "Air India", "indigo": "IndiGo", "spicejet": "SpiceJet", "akasa": "Akasa Air", "vistara": "Vistara", "airasia": "AirAsia India", "emirates": "Emirates", "qatar": "Qatar Airways", "singapore airlines": "Singapore Airlines", "british airways": "British Airways", "lufthansa": "Lufthansa"}
CASE_COLUMNS = ["Case ID", "Submitted At", "Submitted Date", "Airline", "From", "To", "Flight Number", "Travel Date", "Scheduled Time", "Cabin Class", "Seat Number", "Customer Name", "Email", "Phone", "Feedback", "Sentiment", "Confidence (%)", "Priority", "Case Status"]

# This project accepts feedback only when it concerns airline travel or service.
AIRLINE_KEYWORDS = {
    "airline", "airlines", "flight", "flights", "airport", "airports", "plane",
    "aircraft", "cabin", "crew", "pilot", "boarding", "board", "baggage",
    "luggage", "suitcase", "ticket", "booking", "booked", "checkin", "check-in",
    "gate", "terminal", "runway", "seat", "seats", "delay", "delayed",
    "cancelled", "canceled", "layover", "connection", "passport", "fare",
    "economy", "business class", "first class", "mileage", "airways",
}


@st.cache_resource
def load_artifacts():
    """Load saved NLP resources and ML artifacts once per app session."""
    ensure_nltk_resources()
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        if DATA_PATH.exists():
            train_model()
        else:
            raise FileNotFoundError(
                "Missing 'models/' and 'data/Tweets.csv' on server. "
                "Please upload the 'models/' and 'data/' folders to your GitHub repository."
            )
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError("Model training failed. Please check 'data/Tweets.csv' and logs.")
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH), get_stop_words()


def is_airline_related(feedback):
    """Allow only airline/travel-service feedback into prediction tracking."""
    text = feedback.lower()
    return any(keyword in text for keyword in AIRLINE_KEYWORDS)


def detect_airline(feedback):
    """Identify a known airline from feedback when the user chooses auto-detection."""
    text = feedback.lower()
    for alias, airline in AIRLINE_ALIASES.items():
        if alias in text:
            return airline
    return "Not specified"


def suggest_priority(feedback, sentiment):
    """Suggest a support priority; it does not trigger external action automatically."""
    text = feedback.lower()
    high_terms = ("cancelled", "canceled", "stranded", "lost luggage", "safety", "emergency", "missed connection")
    medium_terms = ("delay", "delayed", "baggage", "luggage", "refund", "rude", "complaint", "damaged")
    if sentiment == "negative" and any(term in text for term in high_terms):
        return "High"
    if sentiment == "negative" or any(term in text for term in medium_terms):
        return "Medium"
    return "Low"


def excel_safe(value):
    """Prevent user-entered spreadsheet formulas from executing in Excel."""
    value = "" if value is None else str(value).strip()
    return f"'{value}" if value.startswith(("=", "+", "-", "@")) else value


def style_sheet(sheet):
    """Apply readable formatting and filters to a local case-tracking sheet."""
    fill = PatternFill("solid", fgColor="063970")
    for cell in sheet[1]:
        cell.fill, cell.font = fill, Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for column in sheet.columns:
        sheet.column_dimensions[column[0].column_letter].width = min(max(max(len(str(cell.value or "")) for cell in column) + 2, 12), 34)


def is_real_place_name(value):
    """Verify a city or airport name looks genuine (not digits or keyboard smash)."""
    text = value.strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z\s().-]{1,49}", text):
        return False
    letters = re.sub(r"[^a-z]", "", text.lower())
    return len(letters) >= 2 and len(set(letters)) >= 2


def is_meaningful_feedback(feedback):
    """Reject gibberish, repeated-character spam, or overly short feedback."""
    text = feedback.strip()
    if len(text) < 12:
        return False, "Feedback is too short. Please enter a clear sentence (at least 12 characters)."
    words = re.findall(r"[A-Za-z]{2,}", text)
    if len(words) < 3:
        return False, "Please write at least 3 meaningful words describing your airline experience."
    # Check that most words aren't repeated single characters or random consonant smashes
    vowel_words = [w for w in words if re.search(r"[aeiouyAEIOUY]", w) and len(set(w.lower())) >= 2]
    if len(vowel_words) < 2:
        return False, "Feedback does not look like genuine text. Please enter real words."
    if len(set(w.lower() for w in words)) == 1:
        return False, "Repeated-word spam is not allowed."
    if not is_airline_related(text):
        return False, "This does not appear to be airline-related feedback, so it was not stored."
    return True, ""


def validate_submission(
    airline_choice,
    other_airline,
    origin,
    destination,
    flight_number,
    travel_date,
    seat_number,
    feedback,
    customer_name,
    email,
    phone,
    consent,
    existing_cases,
):
    """Validate all submitted fields and return a list of validation errors."""
    errors = []

    if airline_choice == "Other Airline":
        if not other_airline.strip() or not is_real_place_name(other_airline):
            errors.append("Please enter a valid Airline name.")

    if not origin.strip() or not is_real_place_name(origin):
        errors.append("Please enter a valid 'From' city or airport (e.g., Delhi or DEL).")
    if not destination.strip() or not is_real_place_name(destination):
        errors.append("Please enter a valid 'To' city or airport (e.g., Mumbai or BOM).")
    if origin.strip() and destination.strip() and origin.strip().lower() == destination.strip().lower():
        errors.append("'From' and 'To' cities/airports cannot be the same.")

    if flight_number.strip():
        fn = flight_number.strip().upper()
        if not re.fullmatch(r"[A-Z0-9]{2,3}[-\s]?\d{1,4}[A-Z]?", fn) or re.search(r"\d+", fn).group() == "0" * len(re.search(r"\d+", fn).group()):
            errors.append("Flight number format looks invalid (example: AI101, 6E-204, UK 811).")

    today = date.today()
    if travel_date < (today - timedelta(days=365)) or travel_date > (today + timedelta(days=30)):
        errors.append("Travel date must be within the last 1 year and at most 30 days ahead.")

    if seat_number.strip():
        if not re.fullmatch(r"(?:[1-9]|[1-9]\d)[A-Ka-k]", seat_number.strip()):
            errors.append("Seat number format looks invalid (example: 12A, 4F, 32C).")

    ok_fb, fb_msg = is_meaningful_feedback(feedback)
    if not ok_fb:
        errors.append(fb_msg)

    has_contact = any([customer_name.strip(), email.strip(), phone.strip()])
    if has_contact and not consent:
        errors.append("Tick the consent box before submitting customer contact details.")
    if consent and not (customer_name.strip() and (email.strip() or phone.strip())):
        errors.append("Since consent is ticked, enter a valid customer name and an email or phone number.")

    if customer_name.strip():
        name_clean = customer_name.strip()
        name_letters = re.sub(r"[^a-z]", "", name_clean.lower())
        if not re.fullmatch(r"[A-Za-z][A-Za-z\s.'-]{1,59}", name_clean) or len(set(name_letters)) < 2:
            errors.append("Customer name must contain valid letters only (no numbers or symbols).")

    if email.strip():
        if not re.fullmatch(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", email.strip()):
            errors.append("Please enter a valid email address (example: name@example.com).")

    if phone.strip():
        digits = re.sub(r"[\s()-]", "", phone.strip())
        raw_digits = digits.lstrip("+")
        fake_sequences = {"0123456789", "1234567890", "9876543210"}
        if not re.fullmatch(r"\+?\d{10,15}", digits) or len(set(raw_digits)) <= 2 or raw_digits in fake_sequences:
            errors.append("Please enter a valid 10–15 digit phone number.")

    # Duplicate check against already recorded cases
    if not errors and not existing_cases.empty:
        resolved_airline = (
            detect_airline(feedback)
            if airline_choice == "Auto-detect from feedback"
            else (other_airline.strip() if airline_choice == "Other Airline" else airline_choice)
        )
        dup_mask = (
            (existing_cases["Airline"].astype(str).str.lower() == resolved_airline.lower())
            & (existing_cases["Feedback"].astype(str).str.strip().str.lower() == feedback.strip().lower())
            & (existing_cases["Travel Date"].astype(str) == travel_date.isoformat())
        )
        if dup_mask.any():
            errors.append("This exact feedback for the same airline and travel date is already recorded.")

    return errors


def build_grouped_summary(df, group_columns):
    """Group recorded cases by one or more columns with sentiment and priority counts."""
    if df.empty:
        return pd.DataFrame(columns=list(group_columns) + ["Total Cases", "Positive", "Negative", "Neutral", "High Priority"])
    working = df.copy()
    from_col = working["From"].astype(object).fillna("").astype(str).str.strip()
    to_col = working["To"].astype(object).fillna("").astype(str).str.strip()
    working["Route"] = (from_col.replace("", "Unspecified") + " -> " + to_col.replace("", "Unspecified"))
    for col in group_columns:
        working[col] = working[col].astype(object).fillna("Unspecified").astype(str).str.strip().replace("", "Unspecified")
    grouped = working.groupby(list(group_columns)).size().rename("Total Cases").to_frame()
    for label in ("Positive", "Negative", "Neutral"):
        grouped[label] = working[working["Sentiment"] == label].groupby(list(group_columns)).size()
    grouped["High Priority"] = working[working["Priority"] == "High"].groupby(list(group_columns)).size()
    return grouped.fillna(0).astype(int).reset_index()


RESOLUTION_LOG_COLUMNS = ["Case ID", "Resolved At", "Airline", "Customer Name", "Email", "Phone", "Message", "Notification Status"]
SUMMARY_SHEET_NAMES = {"Daily_Summary", "Airline_Summary", "Cabin_Summary", "Route_Summary", "Resolution_Log"}


def ensure_workbook():
    """Create the local Excel workbook on first run."""
    EXCEL_PATH.parent.mkdir(exist_ok=True)
    if EXCEL_PATH.exists():
        return
    workbook = Workbook()
    workbook.active.title = "All_Feedback"
    summary_specs = {
        "All_Feedback": CASE_COLUMNS,
        "Daily_Summary": ["Submitted Date", "Total Cases", "Positive", "Negative", "Neutral", "High Priority"],
        "Airline_Summary": ["Airline", "Total Cases", "Positive", "Negative", "Neutral", "High Priority"],
        "Cabin_Summary": ["Cabin Class", "Total Cases", "Positive", "Negative", "Neutral", "High Priority"],
        "Route_Summary": ["Route", "Total Cases", "Positive", "Negative", "Neutral", "High Priority"],
        "Resolution_Log": RESOLUTION_LOG_COLUMNS,
    }
    for name, headers in summary_specs.items():
        sheet = workbook[name] if name in workbook.sheetnames else workbook.create_sheet(name)
        sheet.append(headers)
        style_sheet(sheet)
    workbook.save(EXCEL_PATH)


def sheet_name(airline):
    return ("".join("_" if char in '[]:*?/\\' else char for char in airline) or "Other_Airline")[:31]


def refresh_summaries(workbook):
    """Update date-wise, airline-wise, cabin-wise, and route-wise summary sheets."""
    rows = list(workbook["All_Feedback"].iter_rows(min_row=2, values_only=True))
    log = pd.DataFrame(rows, columns=CASE_COLUMNS)
    summary_configs = [
        (["Submitted Date"], "Daily_Summary"),
        (["Airline"], "Airline_Summary"),
        (["Cabin Class"], "Cabin_Summary"),
        (["Route"], "Route_Summary"),
    ]
    for group_cols, summary_name in summary_configs:
        summary = build_grouped_summary(log, group_cols)
        sheet = workbook[summary_name] if summary_name in workbook.sheetnames else workbook.create_sheet(summary_name)
        sheet.delete_rows(1, sheet.max_row)
        sheet.append(list(summary.columns))
        for row in summary.itertuples(index=False, name=None):
            sheet.append(list(row))
        style_sheet(sheet)
    if "Resolution_Log" not in workbook.sheetnames:
        res_sheet = workbook.create_sheet("Resolution_Log")
        res_sheet.append(RESOLUTION_LOG_COLUMNS)
        style_sheet(res_sheet)


def get_setting(key, default=""):
    """Read configuration from environment variables or Streamlit Cloud secrets."""
    env_val = os.getenv(key)
    if env_val is not None and str(env_val).strip():
        return str(env_val).strip()
    try:
        if key in st.secrets:
            sec_val = str(st.secrets[key]).strip()
            if sec_val:
                return sec_val
    except Exception:
        pass
    return default


def send_resolution_notification(record):
    """
    Send 'Your problem has been resolved' to customer contact info when available.

    Returns:
        tuple[str, str, str]: (status_label, user_facing_detail, mailto_link)
    """
    case_id = str(record.get("Case ID", ""))
    customer_name = str(record.get("Customer Name") or "").strip() or "Passenger"
    email_addr = str(record.get("Email") or "").strip()
    phone_num = str(record.get("Phone") or "").strip()
    airline = str(record.get("Airline") or "").strip()

    # Guard against NaN stringification from pandas
    if email_addr.lower() == "nan":
        email_addr = ""
    if phone_num.lower() == "nan":
        phone_num = ""
    if customer_name.lower() == "nan":
        customer_name = "Passenger"

    subject = f"Case {case_id} Resolved - {airline}"
    body = (
        f"Hello {customer_name},\n\n"
        f"Your problem has been resolved (Case ID: {case_id}, Airline: {airline}).\n"
        f"Thank you for sharing your feedback with us.\n"
    )

    if not email_addr and not phone_num:
        return "No Contact Provided", "Case deleted. Customer did not provide optional email or phone.", ""

    mailto_link = ""
    if email_addr:
        mailto_link = f"mailto:{email_addr}?subject={quote(subject)}&body={quote(body)}"

    smtp_host = get_setting("SMTP_HOST")
    smtp_port = int(get_setting("SMTP_PORT", "587"))
    smtp_user = get_setting("SMTP_USER")
    smtp_pass = get_setting("SMTP_PASS")
    smtp_from = get_setting("SMTP_FROM", smtp_user)

    status_parts = []
    if email_addr:
        if smtp_host and smtp_user and smtp_pass:
            try:
                msg = EmailMessage()
                msg["Subject"] = subject
                msg["From"] = smtp_from
                msg["To"] = email_addr
                msg.set_content(body)
                if smtp_port == 465:
                    with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=10) as server:
                        server.login(smtp_user, smtp_pass)
                        server.send_message(msg)
                else:
                    with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
                        server.starttls()
                        server.login(smtp_user, smtp_pass)
                        server.send_message(msg)
                status_parts.append(f"Email sent to {email_addr}")
            except Exception as exc:
                status_parts.append(f"Email failed ({exc})")
        else:
            status_parts.append(f"Email ready for {email_addr} (set SMTP_HOST/SMTP_USER/SMTP_PASS for auto-send)")

    if phone_num:
        status_parts.append(f"SMS message prepared for {phone_num} (SMS API not configured)")

    status_summary = " | ".join(status_parts)
    return status_summary, f"Case {case_id} deleted. {status_summary}", mailto_link


def log_resolution_in_workbook(workbook, record, status_summary):
    """Record resolved case notification status in Excel Resolution_Log sheet."""
    if "Resolution_Log" not in workbook.sheetnames:
        sheet = workbook.create_sheet("Resolution_Log")
        sheet.append(RESOLUTION_LOG_COLUMNS)
    else:
        sheet = workbook["Resolution_Log"]

    row = [
        excel_safe(record.get("Case ID", "")),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        excel_safe(record.get("Airline", "")),
        excel_safe("" if str(record.get("Customer Name", "")).lower() == "nan" else record.get("Customer Name", "")),
        excel_safe("" if str(record.get("Email", "")).lower() == "nan" else record.get("Email", "")),
        excel_safe("" if str(record.get("Phone", "")).lower() == "nan" else record.get("Phone", "")),
        "Your problem has been resolved.",
        excel_safe(status_summary),
    ]
    sheet.append(row)
    style_sheet(sheet)


def delete_case(case_id, record=None):
    """Delete a resolved case from All_Feedback + airline sheet, notify customer, and log resolution."""
    ensure_workbook()
    workbook = load_workbook(EXCEL_PATH)
    deleted = False
    for ws_name in workbook.sheetnames:
        if ws_name in SUMMARY_SHEET_NAMES:
            continue
        sheet = workbook[ws_name]
        rows_to_delete = [
            idx for idx, row in enumerate(sheet.iter_rows(min_row=2, values_only=True), start=2)
            if row and str(row[0]) == str(case_id)
        ]
        for idx in reversed(rows_to_delete):
            sheet.delete_rows(idx, 1)
            deleted = True
        if sheet.max_row >= 1:
            style_sheet(sheet)
    if deleted:
        refresh_summaries(workbook)
        if record is None:
            record = {"Case ID": case_id}
        status_summary, detail_msg, mailto_link = send_resolution_notification(record)
        log_resolution_in_workbook(workbook, record, status_summary)
        workbook.save(EXCEL_PATH)
        return True, detail_msg, mailto_link
    return False, f"Could not find Case ID {case_id}.", ""


def save_case(record):
    """Store one airline-only case in the master, airline, and summary Excel sheets."""
    ensure_workbook()
    workbook = load_workbook(EXCEL_PATH)
    excel_row = [excel_safe(record[column]) for column in CASE_COLUMNS]
    workbook["All_Feedback"].append(excel_row)
    airline_sheet = sheet_name(record["Airline"])
    if airline_sheet not in workbook.sheetnames:
        workbook.create_sheet(airline_sheet).append(CASE_COLUMNS)
    workbook[airline_sheet].append(excel_row)
    style_sheet(workbook["All_Feedback"])
    style_sheet(workbook[airline_sheet])
    refresh_summaries(workbook)
    workbook.save(EXCEL_PATH)


def list_excel_sheets():
    """Return available sheet names in the Excel workbook."""
    ensure_workbook()
    workbook = load_workbook(EXCEL_PATH, read_only=True)
    names = list(workbook.sheetnames)
    workbook.close()
    return names


def load_excel_sheet(selected_sheet):
    """Load one sheet from the Excel workbook for display inside the website."""
    ensure_workbook()
    try:
        return pd.read_excel(EXCEL_PATH, sheet_name=selected_sheet)
    except (OSError, ValueError):
        return pd.DataFrame()


def load_cases():
    ensure_workbook()
    try:
        return pd.read_excel(EXCEL_PATH, sheet_name="All_Feedback")
    except (OSError, ValueError):
        return pd.DataFrame(columns=CASE_COLUMNS)


def hero_image_b64():
    """Return base64 string of the local airplane image when available."""
    if not HERO_IMAGE_PATH.exists():
        return None
    return base64.b64encode(HERO_IMAGE_PATH.read_bytes()).decode("utf-8")


def hero_css(image_b64):
    """Embed the local airplane image in the hero section when it is available."""
    if not image_b64:
        return "linear-gradient(135deg, #071936, #0ea5e9)"
    return (
        "linear-gradient(95deg, rgba(4, 12, 28, 0.94) 0%, "
        "rgba(6, 20, 44, 0.68) 55%, rgba(4, 12, 28, 0.25) 100%), "
        f"url('data:image/png;base64,{image_b64}')"
    )


def app_background_css(image_b64):
    """Create a rich dark atmospheric background with subtle aviation glow."""
    base_layers = (
        "radial-gradient(circle at 15% 15%, rgba(56, 189, 248, 0.16), transparent 42%), "
        "radial-gradient(circle at 85% 80%, rgba(245, 158, 11, 0.14), transparent 45%), "
        "linear-gradient(160deg, rgba(4, 9, 22, 0.92) 0%, rgba(7, 16, 34, 0.88) 50%, rgba(3, 8, 18, 0.95) 100%)"
    )
    if not image_b64:
        return base_layers
    return f"{base_layers}, url('data:image/png;base64,{image_b64}')"


def get_admin_passcode():
    """Read developer passcode from env/secrets or fallback for local testing."""
    return get_setting("ADMIN_PASSCODE", "admin123")


def render_developer_sidebar():
    """Allow the developer to unlock private tabs (Case records & Model performance)."""
    if "is_developer" not in st.session_state:
        st.session_state["is_developer"] = False

    with st.sidebar:
        st.subheader("🔐 Developer Access")
        if st.session_state["is_developer"]:
            st.success("Developer mode active")
            passcode_mode = "Custom env/secret" if get_setting("ADMIN_PASSCODE") else "Local fallback"
            smtp_ready = all(get_setting(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASS"))
            st.caption(f"Passcode: {passcode_mode} | Auto-Email: {'Configured' if smtp_ready else 'Not configured'}")
            if st.button("Lock Developer View"):
                st.session_state["is_developer"] = False
                st.rerun()
        else:
            st.caption("Public visitors only see Analyze feedback and Care dashboard.")
            passcode = st.text_input("Developer passcode", type="password", key="dev_passcode_input")
            if st.button("Unlock Developer Tabs", type="primary"):
                expected = get_admin_passcode()
                if passcode and hmac.compare_digest(passcode, expected):
                    st.session_state["is_developer"] = True
                    st.rerun()
                else:
                    st.error("Invalid passcode.")


def main():
    ensure_workbook()
    render_developer_sidebar()
    image_b64 = hero_image_b64()
    st.markdown(
        f"""<style>
.stApp {{
  background-image: {app_background_css(image_b64)};
  background-size: cover;
  background-position: center;
  background-attachment: fixed;
  color: #f1f5f9;
}}
[data-testid="stHeader"] {{
  background: rgba(5, 11, 24, 0.45);
  backdrop-filter: blur(8px);
}}
[data-testid="stMainBlockContainer"] {{
  background: rgba(8, 16, 34, 0.78);
  backdrop-filter: blur(14px);
  border: 1px solid rgba(56, 189, 248, 0.20);
  border-radius: 24px;
  padding: 2rem 2rem 2.5rem 2rem;
  margin-top: 1.2rem;
  margin-bottom: 2rem;
  box-shadow: 0 20px 55px rgba(0, 0, 0, 0.55);
}}
.hero {{
  background-image: {hero_css(image_b64)};
  background-size: cover;
  background-position: center;
  min-height: 255px;
  border-radius: 20px;
  padding: 2.2rem;
  color: #f8fafc;
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
  border: 1px solid rgba(56, 189, 248, 0.30);
  box-shadow: 0 14px 36px rgba(2, 12, 30, 0.65);
  margin-bottom: 1.2rem;
}}
.hero-badge {{
  display: inline-block;
  width: fit-content;
  padding: 0.28rem 0.8rem;
  margin-bottom: 0.75rem;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #7dd3fc;
  background: rgba(14, 165, 233, 0.16);
  border: 1px solid rgba(56, 189, 248, 0.40);
}}
.hero h1 {{
  margin: 0;
  font-size: 2.25rem;
  font-weight: 800;
  text-shadow: 0 4px 18px rgba(0, 0, 0, 0.6);
}}
.hero p {{
  margin: 0.55rem 0 0;
  font-size: 1.03rem;
  color: #cbd5e1;
}}
[data-testid="stMetric"] {{
  background: rgba(15, 28, 54, 0.75);
  border: 1px solid rgba(56, 189, 248, 0.22);
  border-radius: 14px;
  padding: 0.85rem 1rem;
  box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
}}
.stTabs [data-baseweb="tab-list"] {{
  gap: 0.5rem;
  background: rgba(12, 23, 46, 0.7);
  padding: 0.35rem;
  border-radius: 12px;
  border: 1px solid rgba(148, 163, 184, 0.18);
}}
.stTabs [data-baseweb="tab"] {{
  border-radius: 9px;
  padding: 0.45rem 0.95rem;
  color: #cbd5e1;
  font-weight: 600;
}}
.stTabs [aria-selected="true"] {{
  background: linear-gradient(135deg, rgba(14, 165, 233, 0.28), rgba(56, 189, 248, 0.16));
  color: #7dd3fc !important;
  border: 1px solid rgba(56, 189, 248, 0.45);
}}
.stButton > button, .stFormSubmitButton > button {{
  border-radius: 10px;
  font-weight: 700;
  transition: all 0.2s ease;
}}
.stFormSubmitButton > button[kind="primaryFormSubmit"] {{
  background: linear-gradient(135deg, #0284c7, #38bdf8);
  color: #041020;
  border: none;
  box-shadow: 0 6px 20px rgba(56, 189, 248, 0.32);
}}
.stFormSubmitButton > button[kind="primaryFormSubmit"]:hover {{
  transform: translateY(-1px);
  box-shadow: 0 8px 26px rgba(56, 189, 248, 0.50);
}}
</style>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<section class="hero">'
        '<span class="hero-badge">NLP + ML • REAL-TIME SENTIMENT ENGINE</span>'
        '<h1>Airline Customer Care Dashboard</h1>'
        '<p>Analyze passenger feedback and create local cases for faster support follow-up.</p>'
        '</section>',
        unsafe_allow_html=True,
    )
    try:
        model, vectorizer, stop_words = load_artifacts()
    except Exception as error:
        st.error(str(error))
        st.stop()

    is_developer = st.session_state.get("is_developer", False)
    if is_developer:
        analyze_tab, dashboard_tab, records_tab, model_tab = st.tabs(
            ["Analyze feedback", "Care dashboard", "Case records (Dev)", "Model performance (Dev)"]
        )
    else:
        analyze_tab, dashboard_tab = st.tabs(["Analyze feedback", "Care dashboard"])
        records_tab = None
        model_tab = None
    with analyze_tab:
        st.subheader("Create an airline feedback case")
        st.caption("Only valid airline feedback is analysed and stored. Do not enter PNR, passwords, card data, Aadhaar, or passport details.")
        with st.form("case_form", clear_on_submit=False):
            airline_choice = st.selectbox("Airline", AIRLINES)
            other_airline = st.text_input("Other airline name (required if 'Other Airline' selected)") if airline_choice == "Other Airline" else ""
            c1, c2, c3 = st.columns(3)
            origin = c1.text_input("From city / airport *", placeholder="e.g., Delhi")
            destination = c2.text_input("To city / airport *", placeholder="e.g., Mumbai")
            flight_number = c3.text_input("Flight number (optional)", placeholder="e.g., AI101")
            c1, c2, c3 = st.columns(3)
            travel_date, scheduled_time = c1.date_input("Travel date", value=date.today()), c2.time_input("Scheduled departure time")
            cabin_class = c3.selectbox("Cabin class", ["Economy", "Premium Economy", "Business", "First Class"])
            seat_number = st.text_input("Seat number (optional)", placeholder="e.g., 12A")
            feedback = st.text_area("Customer feedback *", height=125, placeholder="Example: My flight was delayed by 3 hours and baggage support was not helpful.")
            with st.expander("Customer contact details (optional)"):
                st.caption("Details are validated and saved only after consent, for support follow-up.")
                customer_name = st.text_input("Customer name", placeholder="e.g., Rahul Sharma")
                email = st.text_input("Email address", placeholder="e.g., rahul@example.com")
                phone = st.text_input("Phone number", placeholder="e.g., +91 9876543210")
                consent = st.checkbox("I consent to storing these contact details locally for this support case.")
            submitted = st.form_submit_button("Analyze and create case", type="primary")
        if submitted:
            existing_cases = load_cases()
            validation_errors = validate_submission(
                airline_choice,
                other_airline,
                origin,
                destination,
                flight_number,
                travel_date,
                seat_number,
                feedback,
                customer_name,
                email,
                phone,
                consent,
                existing_cases,
            )
            if validation_errors:
                for err in validation_errors:
                    st.error(err)
            else:
                cleaned_text, tokens = clean_and_tokenize(feedback, stop_words)
                if not cleaned_text:
                    st.warning("Please enter meaningful airline words.")
                else:
                    prediction = model.predict(vectorizer.transform([cleaned_text]))[0]
                    probabilities = model.predict_proba(vectorizer.transform([cleaned_text]))[0]
                    airline = detect_airline(feedback) if airline_choice == "Auto-detect from feedback" else (other_airline.strip() if airline_choice == "Other Airline" else airline_choice)
                    record = {
                        "Case ID": f"CASE-{datetime.now():%Y%m%d}-{uuid4().hex[:6].upper()}",
                        "Submitted At": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Submitted Date": datetime.now().strftime("%Y-%m-%d"),
                        "Airline": airline,
                        "From": origin.strip().title(),
                        "To": destination.strip().title(),
                        "Flight Number": flight_number.strip().upper(),
                        "Travel Date": travel_date.isoformat(),
                        "Scheduled Time": scheduled_time.strftime("%H:%M"),
                        "Cabin Class": cabin_class,
                        "Seat Number": seat_number.strip().upper(),
                        "Customer Name": customer_name.strip().title() if consent else "",
                        "Email": email.strip().lower() if consent else "",
                        "Phone": re.sub(r"[\s()-]", "", phone.strip()) if consent else "",
                        "Feedback": feedback.strip(),
                        "Sentiment": prediction.capitalize(),
                        "Confidence (%)": round(float(probabilities.max()) * 100, 2),
                        "Priority": suggest_priority(feedback, prediction),
                        "Case Status": "New",
                    }
                    save_case(record)
                    message = f"Case created: {record['Case ID']} | Sentiment: {record['Sentiment']} | Suggested priority: {record['Priority']}"
                    {"positive": st.success, "negative": st.error}.get(prediction, st.info)(message)
                    st.bar_chart(pd.DataFrame({"Confidence": probabilities}, index=model.classes_))
                    with st.expander("View NLP preprocessing"):
                        st.write("Cleaned text:", cleaned_text); st.write("Tokens:", tokens)

    with dashboard_tab:
        cases = load_cases(); st.subheader("Customer care overview")
        st.caption("Public live summary (individual case records and contact details are hidden).")
        if cases.empty:
            st.info("No valid airline cases have been submitted yet.")
        else:
            counts = cases["Sentiment"].value_counts(); k1,k2,k3,k4,k5 = st.columns(5)
            k1.metric("Total cases",len(cases)); k2.metric("Positive",int(counts.get("Positive",0))); k3.metric("Negative",int(counts.get("Negative",0))); k4.metric("High priority",int((cases["Priority"]=="High").sum())); k5.metric("New cases",int((cases["Case Status"]=="New").sum()))
            c1,c2=st.columns(2); c1.subheader("Sentiment distribution"); c1.bar_chart(counts.reindex(["Positive","Negative","Neutral"],fill_value=0)); c2.subheader("Cases by airline"); c2.bar_chart(cases["Airline"].value_counts())
            c3,c4=st.columns(2); c3.subheader("Priority breakdown"); c3.bar_chart(cases["Priority"].value_counts().reindex(["High","Medium","Low"],fill_value=0)); c4.subheader("Cases by cabin class"); c4.bar_chart(cases["Cabin Class"].value_counts())

    if records_tab is not None:
        with records_tab:
            cases = load_cases()
            st.subheader("Local case records & Excel manager")
            st.caption("Stored in Excel workbook: data/airline_feedback_records.xlsx (synced with the website)")

            if "last_resolution_notice" in st.session_state:
                notice = st.session_state.pop("last_resolution_notice")
                st.success(notice["message"])
                if notice.get("mailto"):
                    st.markdown(f"[📧 Open Email Client with Resolved Message]({notice['mailto']})")

            if cases.empty:
                st.info("No case records are available yet.")
            else:
                # 0. Cases requiring attention (developer-only)
                st.markdown("### 🚨 Cases Requiring Attention (High / Medium Priority)")
                attention_df = cases[cases["Priority"].isin(["High", "Medium"])][
                    ["Case ID", "Airline", "Flight Number", "Sentiment", "Priority", "Case Status", "Feedback"]
                ]
                if attention_df.empty:
                    st.info("No High or Medium priority cases right now.")
                else:
                    st.dataframe(attention_df, width="stretch", hide_index=True)

                st.divider()

                # 1. Filterable all records table
                st.markdown("### 📋 Filterable Case Records")
                selected = st.selectbox("Filter by airline", ["All airlines"] + sorted(cases["Airline"].dropna().unique().tolist()))
                visible = cases if selected == "All airlines" else cases[cases["Airline"] == selected]
                st.dataframe(visible.sort_values("Submitted At", ascending=False), width="stretch", hide_index=True)

                st.divider()

                # 2. Inspect any Excel sheet right inside the website
                st.markdown("### 📑 View Excel Workbook Sheets")
                sheet_names = list_excel_sheets()
                selected_sheet = st.selectbox("Select Excel sheet to view", sheet_names)
                sheet_df = load_excel_sheet(selected_sheet)
                st.dataframe(sheet_df, width="stretch", hide_index=True)
                st.download_button(
                    "Download Excel case workbook",
                    data=EXCEL_PATH.read_bytes(),
                    file_name=EXCEL_PATH.name,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

                st.divider()

                # 3. Last Section: Grouped Case Feeds + Per-Group-Feed Resolve & Delete
                st.markdown("### 📊 Grouped Case Feeds & Resolve / Delete Fixed Cases")
                group_options = {
                    "Date-wise (Per Day)": ["Submitted Date"],
                    "Airline-wise": ["Airline"],
                    "Cabin Class-wise": ["Cabin Class"],
                    "Place / Route-wise (From -> To)": ["Route"],
                    "Date + Airline (Per Day & Airline)": ["Submitted Date", "Airline"],
                    "Date + Cabin + Place": ["Submitted Date", "Cabin Class", "Route"],
                }
                selected_group = st.selectbox("Group cases by", list(group_options.keys()))
                group_cols = group_options[selected_group]
                grouped_df = build_grouped_summary(cases, group_cols)
                st.dataframe(grouped_df, width="stretch", hide_index=True)

                # Build normalized group column values to render each group feed with its own delete option
                working_cases = cases.copy()
                from_col = working_cases["From"].astype(object).fillna("").astype(str).str.strip()
                to_col = working_cases["To"].astype(object).fillna("").astype(str).str.strip()
                working_cases["Route"] = from_col.replace("", "Unspecified") + " -> " + to_col.replace("", "Unspecified")
                for col in group_cols:
                    working_cases[col] = working_cases[col].astype(object).fillna("Unspecified").astype(str).str.strip().replace("", "Unspecified")

                for idx, (group_vals, group_df) in enumerate(working_cases.groupby(group_cols, sort=True)):
                    if not isinstance(group_vals, tuple):
                        group_vals = (group_vals,)
                    feed_title = " | ".join(f"{c}: {v}" for c, v in zip(group_cols, group_vals))
                    with st.expander(f"📁 {feed_title} ({len(group_df)} case(s))", expanded=(idx == 0)):
                        st.dataframe(
                            group_df[["Case ID", "Submitted At", "Airline", "Route", "Cabin Class", "Sentiment", "Priority", "Customer Name", "Email", "Phone", "Feedback"]],
                            width="stretch",
                            hide_index=True,
                        )
                        feed_choices = {
                            f"{r['Case ID']} | {r['Sentiment']} | {str(r['Feedback'])[:50]}": r.to_dict()
                            for _, r in group_df.sort_values("Submitted At", ascending=False).iterrows()
                        }
                        chosen_feed_label = st.selectbox(
                            "Select fixed case in this group feed",
                            list(feed_choices.keys()),
                            key=f"feed_select_{selected_group}_{idx}",
                        )
                        confirm_feed_del = st.checkbox(
                            "Confirm problem is fixed, notify customer ('Your problem has been resolved'), and delete case",
                            key=f"feed_confirm_{selected_group}_{idx}",
                        )
                        if st.button(
                            "Mark Fixed, Notify & Delete",
                            key=f"feed_delete_btn_{selected_group}_{idx}",
                            type="secondary",
                        ):
                            if not confirm_feed_del:
                                st.warning("Please tick the confirmation checkbox first.")
                            else:
                                target_record = feed_choices[chosen_feed_label]
                                ok, detail_msg, mailto_link = delete_case(target_record["Case ID"], record=target_record)
                                if ok:
                                    st.session_state["last_resolution_notice"] = {
                                        "message": detail_msg,
                                        "mailto": mailto_link,
                                    }
                                    st.rerun()
                                else:
                                    st.error(detail_msg)

    if model_tab is not None:
        with model_tab:
            st.subheader("Model performance")
            if not METRICS_PATH.exists(): st.info("Run python train.py to generate model performance details.")
            else:
                metrics=json.loads(METRICS_PATH.read_text(encoding="utf-8")); c1,c2,c3,c4=st.columns(4)
                c1.metric("Accuracy",f"{metrics['accuracy']:.2%}"); c2.metric("Precision",f"{metrics['precision_weighted']:.2%}"); c3.metric("Recall",f"{metrics['recall_weighted']:.2%}"); c4.metric("F1-score",f"{metrics['f1_weighted']:.2%}")
                if Path(CONFUSION_MATRIX_PATH).exists(): st.image(str(CONFUSION_MATRIX_PATH),caption="Confusion matrix")


if __name__ == "__main__":
    main()
