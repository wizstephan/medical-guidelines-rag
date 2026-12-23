# Evaluation set

`questions.jsonl` holds 61 questions written by hand from the three WHO documents:

| Group | Count | What it tests |
|---|---|---|
| Hypertension guideline (English) | 20 | thresholds, targets, drug classes, follow-up, pregnancy, COVID-19 |
| Physical activity guideline (English) | 18 | amounts per age group, definitions (METs, sedentary), pregnancy, disability |
| French questions | 12 | French document, plus 3 French questions answered by the English hypertension guideline (cross-lingual search) |
| Not in the documents | 11 | malaria, vaccines, antibiotics, dengue... the system should say it cannot find the answer |

Each answerable question has a reference answer and the **gold pages**: every page (in any of
the documents) that contains the answer. Many recommendations appear twice in a guideline (in
the executive summary and in the main chapter), and the French "at a glance" booklet repeats
the English recommendations, so gold pages can span documents.

Fields: `id`, `question`, `language`, `answerable`, `reference_answer`, `gold` (`[{doc_id, pages}]`), `kind`.

Page numbers are PDF page numbers (1 = first page of the file), the same numbers the system cites.

Limits: 61 questions is small, so differences of a few points between pipelines are within noise.
The questions were written by one person reading the documents, so they lean towards
recommendation-style facts rather than tables or figures.
