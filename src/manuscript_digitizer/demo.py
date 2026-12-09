"""
Synthetic sample pages for demos.

The names, places and dates below are invented. They follow the layout of real
Bahi ledger pages, so the NLP pipeline, the search and the web app can be shown
without publishing any real manuscript.
"""

from typing import Dict, List, Optional

from .nlp import run_nlp_pipeline
from .storage import write_records

SAMPLE_PAGES: Dict[str, str] = {
    "demo/bahi-12-folio-3.txt": """बही खंगार की नम्बर 12
ठाकुर (राठौर) वासी ग्वालियर के
प्रा0 हरि सिंह बेटा मोहन सिंह पोता गोपाल सिंह
प्रा0 सीता देवी स्त्री हरि सिंह
मिती चैत सुदी 5 सम्बत 2001
जात राजपूत तोमर वासी आगरा
प्रा0 राम कुमार के भाई श्याम लाल व विजय""",
    "demo/bahi-12-folio-4.txt": """बही खंगार की नम्बर 12
ब्राह्मण (शर्मा) वासी मथुरा के
प्रा0 शंकर लाल बेटा रमेश चंद पोता दिनेश
प्रा0 पार्वती देवी स्त्री शंकर लाल
मिती माघ बदी 7 सम्बत 1998""",
    "demo/bahi-15-folio-1.txt": """बही खंगार की नम्बर 15
जाट (चौधरी) वासी भरतपुर के
प्रा0 फतेह सिंह बेटा बलवंत सिंह
प्रा0 विजय पाल के भाई अजय पाल व संजय पाल
मिती कार्तिक सुदी 11 सम्बत 2005""",
}

# The first page, shown in the web app's text box.
SAMPLE_TEXT = SAMPLE_PAGES["demo/bahi-12-folio-3.txt"]


def load_demo_data(db_path: Optional[str] = None) -> List[int]:
    """
    Run the pipeline over the sample pages and store the results.

    Safe to repeat: storing a page again replaces its earlier records.
    Returns the document ids.
    """
    doc_ids = []
    for file_name, text in SAMPLE_PAGES.items():
        records = run_nlp_pipeline(text, file_name=file_name)
        doc_ids.append(write_records(records, file_name=file_name, db_path=db_path))
    return doc_ids
