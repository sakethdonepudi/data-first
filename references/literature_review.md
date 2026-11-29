# Literature Review

This review does two things. First, it examines the paper that motivated DATAFIRST and
states precisely which of its ideas transfer to a small tabular experiment. Second, it
places the study in the wider literature on data quality, missing data and evaluation
under class imbalance.

A note on scope: DATAFIRST is an introductory independent study. It is not a
reproduction of the anchor paper, and no collaboration with or supervision by its author
is implied.

---

## 1. Anchor paper

Alam, F. F., & Shehu, A. (2022). *Data Size and Quality Matter: Generating
Physically-Realistic Distance Maps of Protein Tertiary Structures.* Biomolecules, 12(7),
908. https://doi.org/10.3390/biom12070908

Open access (CC BY 4.0). The full text was read from PubMed Central (PMC9313347).

### What problem the paper addresses

AlphaFold2 can produce a single, accurate equilibrium structure for a protein. A single
structure is not enough to describe a protein's structural plasticity: the same molecule
can adopt a range of conformations. The paper works on the problem of generating a
*multi-structure view*: a set of plausible distance maps for a protein, not just one.

A distance map is an N × N matrix of Euclidean distances between the central carbon
atoms of the N amino acids in a chain. Binarising it at 8 Å produces a contact map, which
looks like an image and can be modelled with convolutional generative networks. The
model family is a conditional variational autoencoder with a spatial pyramidal pooling
layer (CVAE-SPP), which accepts distance maps of varying sizes. The paper's own
contribution is β-CVAE-SPP, which adds a disentanglement term to the loss.

### How data quality and quantity are treated

This is the part relevant to DATAFIRST. The authors do not treat the training set as a
fixed background condition. They construct it deliberately along two axes:

**Input quality.** Three non-redundant views of the Protein Data Bank, extracted with
PISCES on 22 February 2022, differing only in the allowed X-ray resolution:

| Input dataset | Resolution bound | Structures |
|---|---|---|
| res0.0–2.0 | 2.0 Å (best quality) | 3,626 |
| res0.0–2.5 | 2.5 Å | 4,639 |
| res0.0–3.0 | 3.0 Å (lowest quality) | 5,116 |

Lower quality buys more data. That trade-off is the point: the largest input dataset is
also the least reliable one.

**Training composition.** From each input dataset, fixed-size fragments are extracted and
five training sets are built, varying the mix of fragment lengths (N = 64, 72, 90): all
64×64, then 70–30, 50–50, 40–30–30 and 34–33–33 splits. Composition is therefore varied
while the underlying input is held fixed, and vice versa.

### Evaluation

Generated maps are not scored against a single "correct" structure. Each map is
summarised by three structural statistics, and the distribution of each statistic is
compared between generated and training data using earth mover's distance (EMD):

- **% Backbone**: share of consecutive CA atoms within 4.0 Å.
- **SR-Score**: short-range contacts (|i − j| ≤ 4, distance ≤ 8 Å), normalised by chain
  length.
- **LR-Score**: the same for long-range contacts (|i − j| > 4).

Each model is trained three times per configuration, and error bars are reported. This is
a distributional comparison, not a per-sample accuracy, which is appropriate because the
target is a set of plausible structures rather than one answer.

### Main findings

- β-CVAE-SPP performs at least as well as CVAE-SPP and generally better at recovering the
  backbone; disentanglement does not hurt generation quality. β is fixed at 10 after a
  sweep.
- Reconstruction of the backbone stays high (about 93%) across configurations, so this
  metric is not very discriminative.
- **Input quality matters most for long-range contacts.** The lowest-resolution input
  (res0.0–3.0) gives the highest EMD on LR-Score across all training configurations. In
  other words, poorer training data damages the model's ability to learn long-range
  structural patterns.
- **Composition matters too.** The uniform 64×64 set and the 50–50 mix perform best; the
  more diverse mixes do not automatically help. Diversity is not a free good.
- Adding lower-quality structures to increase dataset size can therefore hurt the very
  patterns the model needs.

### Limitations the authors acknowledge or that follow from the design

- The study is about generated *distributions*, so "quality" is measured by similarity to
  the training distribution, not by downstream biological usefulness.
- Only X-ray structures are used, which excludes NMR and cryo-EM conformations.
- Input quality is controlled through a single proxy (resolution), and size is
  confounded with quality across the three input sets.
- The models are expensive and the study is limited to one architecture family.

### What transfers to DATAFIRST, and what does not

**Transfers:**

1. Treat data quality as an independent variable with controlled levels, not as a
   constant to be cleaned up before the "real" work starts.
2. Separate the source data from the training-set construction, and vary one at a time.
3. Expect effects to be metric-specific. In Alam and Shehu, quality barely affected
   short-range contacts but clearly affected long-range ones. DATAFIRST finds the
   analogue: cleaning helps recall under missingness and hurts it under noise.
4. Report run-to-run variation rather than a single number.
5. Take domain constraints seriously. Their maps must be physically realistic; our
   corrupted records must be plausible enough to interpret.

**Does not transfer:**

- The domain, the model class (convolutional VAE versus Random Forest), the data type
  (image-like matrices versus tabular rows) and the evaluation target (distributional
  similarity versus held-out classification) are all different.
- Their quality variation is a natural property of experimental structures; ours is
  deliberately injected damage. Simulated corruption can be measured exactly, which is an
  advantage for a controlled experiment and a limitation for realism.

The relationship is methodological inspiration, not reproduction.

### A note on affiliation

The paper lists both authors at George Mason University, where the research was carried
out in 2022. Dr. Fardina Alam is now a Lecturer in the Department of Computer Science at
the University of Maryland, College Park, and Faculty Director of the Data Science M.S.
program (confirmed on the UMD CS department pages and the CMNS program page). DATAFIRST
was not supervised by her, is not affiliated with any UMD laboratory, and does not claim
her involvement.

---

## 2. Supporting literature

### Data quality as a first-class problem

Sambasivan, N., Kapania, S., Highfill, H., Akrong, D., Paritosh, P., & Aroyo, L. (2021).
*"Everyone wants to do the model work, not the data work": Data Cascades in High-Stakes
AI.* CHI 2021. https://doi.org/10.1145/3411764.3445518

An interview study across high-stakes AI deployments in India, East and West Africa, and
the United States. The authors describe "data cascades": small unresolved data quality
problems that compound into system failures much later, after models are deployed. The
finding that matters here is organisational as much as technical: data work is
under-resourced relative to modelling, and its failures surface far from their cause.
DATAFIRST is a controlled, small-scale demonstration of the same principle, with the
advantage that the damage is measurable.

### Data-centric AI and data quality assessment

Gupta, N., Mujumdar, S., Patel, H., Masuda, S., Panwar, N., Bandyopadhyay, S., Mehta, S.,
Guttula, S., Afzal, S., Mittal, R. S., & Munigala, V. (2021). *Data Quality for Machine
Learning Tasks.* KDD 2021 Tutorial. https://doi.org/10.1145/3447548.3470817

An IBM Research tutorial that surveys data quality assessment and remediation for machine
learning across structured, unstructured and spatio-temporal data. Its framing is the closest
match to this project's premise: modelling effort has historically outweighed data effort, and
assessing quality with explicit metrics is a prerequisite for choosing a remediation. It is a
tutorial rather than a primary empirical study, so it is cited for the framing and the taxonomy
of quality problems, not for numerical findings. DATAFIRST is a small controlled instance of
the kind of assessment the tutorial describes: define the defect, measure it, treat it, and
check whether the treatment helped.

### Missing-data treatment

Jadhav, A., Pramod, D., & Ramanathan, K. (2019). *Comparison of Performance of Data
Imputation Methods for Numeric Dataset.* Applied Artificial Intelligence, 33(10),
879–897. https://doi.org/10.1080/08839514.2019.1637138

A comparative study of imputation methods (mean, median, mode, regression, k-nearest
neighbours and others) on several numeric datasets, evaluated by how well downstream
classifiers perform. Its practical conclusion is the one adopted here: simple imputation
is a reasonable baseline, and more elaborate methods do not automatically justify their
complexity. DATAFIRST uses median imputation for exactly that reason, and treats it as a
baseline rather than as a recommendation.

Little, R. J. A., & Rubin, D. B. (2019). *Statistical Analysis with Missing Data*
(3rd ed.). Wiley.

The standard treatment of missing-data mechanisms: MCAR (missing completely at random),
MAR (missing at random given observed variables) and MNAR (missing not at random). This
distinction matters for interpreting our result. Our corruption is MCAR by construction:
cells are removed independently of their values. Real sensor missingness is often MAR or
MNAR (a sensor fails when it overheats, a reading is dropped when it is implausible), and
median imputation is biased under MNAR. The positive imputation result in this study is
therefore conditional on the MCAR design.

### Evaluation under class imbalance

Saito, T., & Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than
the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE, 10(3),
e0118432. https://doi.org/10.1371/journal.pone.0118432

Shows that ROC curves can look optimistic on imbalanced data because the large number of
true negatives dominates the false positive rate, while precision-recall curves respond
to the rare class directly. DATAFIRST reports both, and treats average precision as the
primary summary of ranking quality, which is the practical implication of this paper.

### The dataset

Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance
Applications.* 2020 Third International Conference on Artificial Intelligence for
Industries (AI4I), 89–93.
https://doi.org/10.1109/AI4I49448.2020.00023

The introductory paper for the AI4I 2020 dataset. It describes the synthetic generation
process and the five failure modes, and argues that explainability is a requirement in
maintenance settings. DATAFIRST uses the dataset as a controlled testbed, not as a
predictive maintenance solution, and does not attempt to interpret individual
predictions causally.

### Implementation details

Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of
Machine Learning Research, 12, 2825–2830.

The library used throughout, including `RandomForestClassifier`, whose native support for
missing values in `DecisionTreeClassifier` and the forest ensembles is documented in the
scikit-learn user guide (section 1.11.5, "Support for missing values"). That native
support is what allows Experiment B to train on corrupted data without imputation, so the
corrupted and remediated conditions stay distinct.

---

## 3. Summary of the gap this study occupies

The literature is clear that data quality affects models, and that the effect depends on
which quality problem and which metric. What is missing from a beginner's typical
experience is a small, fully reproducible demonstration that separates two mechanisms,
treats cleaning as a treatment with costs as well as benefits, and reports a negative
result when one appears.

DATAFIRST does not claim to discover anything new about data quality. It demonstrates,
with measured numbers, that:

1. Training-data damage reduces performance in both mechanisms tested;
2. median imputation recovers part of the loss from missingness;
3. IQR clipping does not recover loss from measurement noise, and carries its own cost.

Point 3 is the least obvious and the most useful to a practitioner, and it is consistent
with the wider literature's message that no single preprocessing step is universally
beneficial.

---

## References

1. Alam, F. F., & Shehu, A. (2022). Data Size and Quality Matter: Generating
   Physically-Realistic Distance Maps of Protein Tertiary Structures. *Biomolecules*,
   12(7), 908. https://doi.org/10.3390/biom12070908
2. Sambasivan, N., Kapania, S., Highfill, H., Akrong, D., Paritosh, P., & Aroyo, L.
   (2021). "Everyone wants to do the model work, not the data work": Data Cascades in
   High-Stakes AI. *CHI 2021*. https://doi.org/10.1145/3411764.3445518
3. Jadhav, A., Pramod, D., & Ramanathan, K. (2019). Comparison of Performance of Data
   Imputation Methods for Numeric Dataset. *Applied Artificial Intelligence*, 33(10),
   879–897. https://doi.org/10.1080/08839514.2019.1637138
4. Little, R. J. A., & Rubin, D. B. (2019). *Statistical Analysis with Missing Data*
   (3rd ed.). Wiley.
5. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than
   the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*,
   10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
6. Matzka, S. (2020). Explainable Artificial Intelligence for Predictive Maintenance
   Applications. *2020 Third International Conference on Artificial Intelligence for
   Industries (AI4I)*, 89–93. https://doi.org/10.1109/AI4I49448.2020.00023
7. Gupta, N., Mujumdar, S., Patel, H., Masuda, S., Panwar, N., Bandyopadhyay, S., Mehta, S.,
   Guttula, S., Afzal, S., Mittal, R. S., & Munigala, V. (2021). Data Quality for Machine
   Learning Tasks. *KDD 2021 Tutorial*. https://doi.org/10.1145/3447548.3470817
8. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of
   Machine Learning Research*, 12, 2825–2830.

All DOIs above were resolved during preparation. The Alam and Shehu paper was read in
full from PubMed Central; the others were verified bibliographically and, where openly
available, consulted in full.
