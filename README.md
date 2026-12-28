# AI Medical Report Summarizer

## Run
    pip install -r requirements.txt
    streamlit run app.py

The first summary downloads the model (about 1.2 GB), so internet is needed once.
For image reports, also install the Tesseract OCR program. PDF and text work without it.

## How it works
1. Text extraction: pdfplumber (PDF), Tesseract (images)
2. Value check: regex finds test values and compares them with typical ranges
3. Summary: DistilBART, a pre-trained transformer, in 500-word chunks

## Test with
Patient reports tiredness and increased thirst for two weeks.
Hemoglobin: 10.2  Fasting Blood Sugar: 145  HbA1c: 7.1  Creatinine: 0.9

## Limitations
- The model was trained on news articles, not medical text, so summaries can miss or distort facts.
- Only six tests are checked. Ranges ignore age, sex and lab differences.
- Scanned PDFs have no text layer; upload them as images.

## Future work
Fine-tune on a clinical summarization dataset, add more tests, add Tamil output.
