import re
from datetime import date
from html import escape
import pdfplumber
import streamlit as st
from PIL import Image
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL = "facebook/bart-large-cnn"

TESTS = {
    "Hemoglobin": (r"h(?:a)?emoglobin|\bhb\b", 12.0, 17.5, "g/dL"),
    "Fasting glucose": (r"fasting (?:blood )?(?:sugar|glucose)|\bfbs\b", 70, 99, "mg/dL"),
    "HbA1c": (r"hba1c", 4.0, 5.6, "%"),
    "Total cholesterol": (r"total cholesterol", 0, 199, "mg/dL"),
    "Creatinine": (r"(?:serum )?creatinine", 0.6, 1.3, "mg/dL"),
    "TSH": (r"\btsh\b", 0.4, 4.0, "mIU/L"),
}
COLORS = {"Low": "#d97706", "High": "#dc2626", "Normal": "#059669"}
AVATARS = {"Female": "👩", "Male": "👨", "Other": "🧑"}

CSS = """<style>
.page {background:white; color:#1f2937; max-width:760px; margin:auto; padding:28px;
       border:1px solid #d1d5db; border-top:10px solid #0f766e; font-family:Arial;}
.head {text-align:center; border-bottom:2px solid #0f766e; padding-bottom:10px;}
.head h2 {margin:0; color:#0f766e;}
.patient {display:flex; gap:16px; align-items:center; background:#f0fdfa;
          padding:12px; margin:14px 0; border-radius:8px;}
.avatar {font-size:54px;}
.page h3 {color:#0f766e; border-bottom:1px solid #d1d5db;}
.page table {width:100%; border-collapse:collapse;}
.page td, .page th {border:1px solid #d1d5db; padding:7px; text-align:left;}
.sign {text-align:right; margin-top:40px;}
.note {font-size:12px; color:#6b7280; text-align:center;}
</style>"""

@st.cache_resource
def load_model():
    return AutoTokenizer.from_pretrained(MODEL), AutoModelForSeq2SeqLM.from_pretrained(MODEL)

def read_report(file):
    name = file.name.lower()
    if name.endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    if name.endswith((".png", ".jpg", ".jpeg")):
        import pytesseract
        return pytesseract.image_to_string(Image.open(file))
    return file.read().decode("utf-8", errors="ignore")

def summarize(text):
    tok, model = load_model()
    words = text.split()
    parts = []
    for i in range(0, len(words), 500):
        chunk = " ".join(words[i:i + 500])
        if len(chunk.split()) < 40:
            parts.append(chunk)
            continue
        ids = tok(chunk, return_tensors="pt", truncation=True, max_length=1024)
        out = model.generate(**ids, max_length=130, min_length=20, num_beams=4)
        parts.append(tok.decode(out[0], skip_special_tokens=True))
    return " ".join(parts)

def build_report(hospital, info, avatar, text, summary):
    rows = ""
    for test, (pattern, low, high, unit) in TESTS.items():
        m = re.search(rf"(?:{pattern})\s*(?:\([^)\n]*\))?\s*[:=\-]?\s*(\d+(?:\.\d+)?)", text, re.I)
        if m:
            v = float(m.group(1))
            s = "Low" if v < low else "High" if v > high else "Normal"
            rows += (f"<tr><td>{test}</td><td>{v} {unit}</td><td>{low} - {high}</td>"
                     f"<td style='color:{COLORS[s]}'><b>{s}</b></td></tr>")
    advice = " ".join(s for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
                      if re.search(r"advised|recommend|follow.?up|prescribed", s, re.I))
    details = "".join(f"<div><b>{k}:</b> {escape(str(val))}</div>" for k, val in info.items())
    return f"""{CSS}<div class="page">
<div class="head"><h2>🏥 {escape(hospital)}</h2>Medical Summary Report</div>
<div class="patient"><div class="avatar">{avatar}</div><div>{details}</div></div>
<h3>Lab results</h3>
<table><tr><th>Test</th><th>Result</th><th>Range</th><th>Status</th></tr>{rows}</table>
<h3>Clinical summary</h3><p>{escape(summary)}</p>
<h3>Advice</h3><p>{escape(advice) or "None found"}</p>
<div class="sign">______________<br>Doctor signature</div>
<p class="note">Academic project. AI generated, not a diagnosis.</p></div>"""

def main():
    st.set_page_config(page_title="MediSum", page_icon="🏥")
    st.title("🏥 MediSum")

    with st.sidebar:
        st.header("Patient details")
        hospital = st.text_input("Hospital name", "Sample Multispeciality Hospital")
        name = st.text_input("Patient name", "Test Patient")
        pid = st.text_input("Patient ID", "P-001")
        age = st.number_input("Age", 0, 120, 45)
        gender = st.selectbox("Gender", list(AVATARS))
        doctor = st.text_input("Doctor name", "Dr. Sample")
        day = st.date_input("Report date", date.today())

    file = st.file_uploader("Upload report", type=["pdf", "txt", "png", "jpg", "jpeg"])
    pasted = st.text_area("Or paste the report text", height=180)

    if st.button("Generate report"):
        try:
            text = read_report(file) if file else pasted
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            return
        if not text.strip():
            st.warning("No text found. Upload a clearer file or paste the text.")
            return
        info = {"Name": name, "Patient ID": pid, "Age / Gender": f"{age} / {gender}",
                "Doctor": doctor, "Date": day.strftime("%d-%m-%Y")}
        with st.spinner("Preparing report..."):
            st.session_state.report = build_report(
                hospital, info, AVATARS[gender], text, summarize(text))

    if "report" in st.session_state:
        st.html(st.session_state.report)
        st.download_button("Download report", '<meta charset="utf-8">' + st.session_state.report,
                           "medical_report.html", "text/html")

if __name__ == "__main__":
    main()