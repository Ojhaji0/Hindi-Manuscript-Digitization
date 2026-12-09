---
title: Hindi Manuscript Digitizer
emoji: 📜
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: OCR + NLP for handwritten Hindi genealogy ledgers
---

# Hindi Manuscript Digitizer

Turns handwritten Hindi (Bahi) genealogy ledgers into a searchable database:
OCR, then rule-based NLP that extracts people, relations, caste, place and
ritual dates, then spelling-tolerant name search.

- **Extract:** paste ledger text (a sample page is filled in) or upload a page
  image, which is read with Tesseract's Hindi model.
- **Search:** find people by name even when the spelling differs,
  for example रामकुमार finds राम कुमार.
- **Database:** what is stored so far.

The database starts with three synthetic sample pages. Records you save are
visible to other visitors and are lost when the Space restarts.

Source code, tests and documentation:
https://github.com/Ojhaji0/Hindi-Manuscript-Digitization
