# 1 Data

**Question.** Who is analysed and do the migraine patients who stopped before the Pain Disability Index differ from
those who finished it?

**What the study measures.**
- The cohort. These are migraine patients with all seven index items.
- The respondents outside the cohort by the first rule each one fails. The rules are, in order, the migraine branch
  and the seven index items.
- The shape of the index total in the cohort by its skewness and the patients at 0 and at 70.
- The predictor columns of the model frame.
- The number of model columns the leakage check looked at.
- The out-of-fold AUC of a classifier that tells dropouts, the migraine patients who answered no index item, from
  completers on the questions most dropouts reached. Each patient is scored by a model that never saw them.

**Unit of resampling.** The patient. The interval comes from resampling dropouts and completers with the predictions
held fixed.

**What withdraws a claim.**
- The real mirror gives a cohort other than 543 patients. The frame then refuses to build.
- A model column comes from an index item or an excluded disability item. The leakage check then refuses the frame.
- The lower limit of the dropout AUC's interval lies above the 95th percentile of the AUCs with the dropout label
  shuffled 500 times. The statement that no difference between dropouts and completers was detected on the questions
  they reached is then withdrawn. The shuffled reference holds the predictions fixed and is therefore narrower than a
  refitted one. As a result, the rule leans towards finding a difference.

Dropouts never reached the later instruments. Whether they differ there cannot be tested on these data.

**Run.**

```bash
uv run python studies/01_data/study.py
```
