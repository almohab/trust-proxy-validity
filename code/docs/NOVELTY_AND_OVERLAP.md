# Final novelty assessment and overlap check (14 December 2026)

## Search performed

arXiv (newest-first, abstract queries on explanation / saliency / trust × external validation, distribution
shift, model selection, Camelyon17, dermoscopy, accuracy-on-the-line in medicine), web search for 2026
publications and preprints, and full reading of the three methodological anchors (Miller 2021, Wenzel 2022,
Bungert 2023). TRAX was read in full.

## Closest work

| Work | Overlap | What remains distinct here |
| --- | --- | --- |
| Pisarcik et al., *Array* 2026 (TRAX), doi:10.1016/j.array.2026.101234 | Same trust factors (re-implemented, cited) | TRAX never tests its score against real external performance; here that is the primary estimand. TRAX used MedMNIST, synthetic degradations, CNNs, one setting per metric |
| Wenzel et al., NeurIPS 2022 | Adjusted predictiveness of ID metrics (ECE, NLL, corruption and adversarial error) for OOD accuracy; includes Camelyon17-WILDS | No explanation metrics, no plausibility, no medical-specific design, no reliability analysis, seeds not replicated. Here calibration and corruption proxies are a medical **replication**; explanation trust is new |
| Miller et al., ICML 2021 | ID–OOD accuracy relation across model populations | Camelyon17 showed no clear trend (variance persisting over 10 seeds), which motivates asking whether any other proxy explains it |
| Bungert et al., MICCAI 2023 | Medical failure detection under acquisition shift (includes Barcelona dermoscopy) | Per-image confidence scoring, not model selection or explanation trust |
| Chapagai, Gurtatta & Cambria, arXiv 2611.05011 (Nov 2026, preprint) | Saliency vs external errors in chest X-ray | Per-image error detection, chest X-ray, 2 architectures. Excluded modality here; different (model-level) question |
| Zhang et al., arXiv 2611.29955 (Nov 2026, course project preprint) | Rank reversal of 2 models across chest X-ray datasets | Two models; no proxies tested |
| Bahumanya et al., arXiv 2608.07062 (Aug 2026, preprint) | Explanation stability under test-time adaptation, Camelyon17 | Stability as an outcome of adaptation, not as a selection proxy |
| Kozachok et al., *Cancers* 2026, doi:10.3390/cancers18233873 | Choosing augmentation on held-out dermoscopy institutions (HAM10000, BCN20000) | Selects augmentation policies; no trust proxies |
| Tomsett et al. AAAI 2020; Fresz et al. FAccT 2024 | Psychometric reliability of saliency metrics | Method-ranking level; here model-level reliability and criterion validity |

**Conclusion.** No study found tests whether model-level explanation-trust scores (or plausibility) measured
in-distribution predict real external-site performance beyond ID AUROC, with configuration-level inference,
seed-replicated reliability and a locked external evaluation. The calibration and corruption parts are framed
as a medical-imaging replication of Wenzel et al., not as new. Risk: fast-moving 2026 preprints; a re-search
is scheduled immediately before manuscript writing.

## Overlap with the researcher's previous work

Topics reported: tuberculosis (chest X-ray), skin cancer classification, pneumonia, brain tumour, breast
cancer, causal inference, and a review "Explainable AI in Medicine and Bioinformatics: Evaluation Gaps and
Future Directions".

- **Methodological overlap: low.** This study builds no new classifier and makes no accuracy claim; it is a
  validity study of trust measurements across a model population, with a locked external evaluation. Chest
  X-ray (tuberculosis, pneumonia) is excluded.
- **Closest prior topic: skin cancer classification.** If that work used HAM10000, reusing a public dataset
  is not overlap; reusing its trained models, figures or text would be. Nothing is reused here.
- **Review on XAI evaluation gaps.** Likely the most relevant prior paper: it can be cited to motivate the
  gap, provided the new paper does not repeat its text. The review could not be located by its title, so its
  claims have not been compared yet.
- **Textual overlap.** No manuscript text exists yet. Before submission the draft should be checked against
  your PDFs (Array screens submissions with similarity tools).

**Needed from you:** DOIs or PDFs of these papers, so the methodological comparison can be completed and
the review cited correctly.
