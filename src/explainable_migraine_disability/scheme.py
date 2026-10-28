"""Which columns does the mirror hold and which answers may each column take?

I am declaring every public column of the frozen mirror with its block, its role and its answer set. The block
is the survey section of a column. Its role decides whether it may enter a model. Every check on the data
reads the answer set, so an answer outside it stops the loader. Published instruments keep their item order.
Items of the survey's own design carry a short English topic label as their name.
"""

from dataclasses import dataclass

ROLE_PREDICTOR = "predictor"
ROLE_OUTCOME = "outcome"
ROLE_COHORT = "cohort"
ROLE_EXCLUDED = "excluded"

ROLE_LABELS = {
    ROLE_PREDICTOR: "The column may predict the Pain Disability Index.",
    ROLE_OUTCOME: "The column is one of the seven index items that sum to the outcome.",
    ROLE_COHORT: "The column selects the migraine patients and never enters a model.",
    ROLE_EXCLUDED: "The column measures disability itself and never enters a model.",
}


@dataclass(frozen=True)
class AnswerSet:
    """Holds the answers one column may take.

    Attributes:
        name: The name of the answer set.
        codes: The allowed whole numbers or None for a count.
        count_high: The largest allowed count or None where no bound follows from the question.
        labels: An English label for each code of a nominal answer set or None for an ordered one.
    """

    name: str
    codes: tuple[int, ...] | None
    count_high: int | None = None
    labels: dict[int, str] | None = None

    @property
    def is_nominal(self) -> bool:
        """I am reporting whether the codes name categories without an order."""
        return self.labels is not None


@dataclass(frozen=True)
class Column:
    """Holds one declared column of the mirror."""

    name: str
    block: str
    role: str
    answers: AnswerSet


def _ordered(name: str, low: int, high: int) -> AnswerSet:
    """I am building an ordered answer set of the whole numbers from low to high."""
    return AnswerSet(name=name, codes=tuple(range(low, high + 1)))


YES_NO = _ordered("yes_no", 0, 1)
PDI_ITEM = _ordered("pdi_item_0_to_10", 0, 10)
PAIN_0_TO_10 = _ordered("pain_0_to_10", 0, 10)
CHS_AGREEMENT = _ordered("chs_agreement_1_to_5", 1, 5)
DASS_FREQUENCY = _ordered("dass_frequency_0_to_3", 0, 3)
HMSE_AGREEMENT = _ordered("hmse_agreement_1_to_7", 1, 7)
PCS_FREQUENCY = _ordered("pcs_frequency_0_to_4", 0, 4)
FSK_AGREEMENT = _ordered("fsk_agreement_0_to_5", 0, 5)
CERQ_AGREEMENT = _ordered("cerq_agreement_1_to_5", 1, 5)
DURATION = _ordered("duration_1_to_7", 1, 7)
TOWN_SIZE = _ordered("town_size_1_to_3", 1, 3)
QUALITY = _ordered("quality_0_to_3", 0, 3)
CONFIDENCE = _ordered("confidence_0_to_2", 0, 2)
SLEEP_QUALITY = _ordered("sleep_quality_0_to_3", 0, 3)
PENSION = _ordered("pension_0_to_2", 0, 2)
SF12_HEALTH = _ordered("sf12_health_1_to_5", 1, 5)
SF12_LIMIT = _ordered("sf12_limit_1_to_3", 1, 3)
SF12_FREQUENCY_5 = _ordered("sf12_frequency_1_to_5", 1, 5)
SF12_PAIN = _ordered("sf12_pain_1_to_5", 1, 5)
SF12_FREQUENCY_6 = _ordered("sf12_frequency_1_to_6", 1, 6)
PERCENT = _ordered("percent_0_to_100", 0, 100)
# The codes are ISCED 2011 levels of education. They skip the levels no answer reaches.
EDUCATION_ISCED = AnswerSet(name="education_isced_2011", codes=(2, 3, 6, 7, 8))

COUNT = AnswerSet(name="count", codes=None)
DAYS_IN_4_WEEKS = AnswerSet(name="days_in_4_weeks", codes=None, count_high=28)
DAYS_IN_MONTH = AnswerSet(name="days_in_month", codes=None, count_high=31)
DAYS_IN_3_MONTHS = AnswerSet(name="days_in_3_months", codes=None, count_high=92)

RESPONDENT_GROUP = AnswerSet(
    name="respondent_group",
    codes=(1, 2, 3, 4, 5),
    labels={
        1: "has migraine",
        2: "has cluster headache",
        3: "relative of a person with migraine",
        4: "relative of a person with cluster headache",
        5: "not affected by headache",
    },
)
SEX = AnswerSet(name="sex", codes=(1, 2, 3), labels={1: "female", 2: "male", 3: "diverse"})
EMPLOYMENT = AnswerSet(
    name="employment",
    codes=(1, 2, 3, 4, 5, 6),
    labels={
        1: "employee",
        2: "civil servant",
        3: "self-employed",
        4: "in education",
        5: "unemployed",
        6: "permanently unable to work or retired",
    },
)
MARITAL_STATUS = AnswerSet(
    name="marital_status",
    codes=(1, 2, 3, 4),
    labels={1: "single", 2: "married", 3: "divorced", 4: "widowed"},
)
DIAGNOSED_BY = AnswerSet(
    name="diagnosed_by",
    codes=(1, 2, 3, 4, 5),
    labels={
        1: "neurologist",
        2: "general practitioner",
        3: "pain specialist",
        4: "physician of another specialty",
        5: "self after an internet search",
    },
)
MENTAL_HEALTH_TREATMENT = AnswerSet(
    name="mental_health_treatment",
    codes=(1, 2, 3, 4),
    labels={
        1: "in treatment",
        2: "on a waiting list",
        3: "not in treatment and wanting it",
        4: "not in treatment and not wanting it",
    },
)


def _block(block: str, role: str, answers: AnswerSet, names: list[str]) -> list[Column]:
    """I am declaring a run of columns that share one block, one role and one answer set."""
    return [Column(name=name, block=block, role=role, answers=answers) for name in names]


# The Cluster Headache Scale holds 36 items. Items 12 to 15 and 24 to 33 restate disability.
_CHS_TOPICS = [
    "treatment_satisfied",
    "treatment_effective",
    "medication_tolerated",
    "acute_medication_reliable",
    "side_effects_suffer",
    "side_effects_acute",
    "side_effects_preventive",
    "fear_worsening",
    "fear_attack",
    "panic_next_attack",
    "worry_next_attack",
    "illness_rules_life",
    "restricted_daily_life",
    "illness_dominates_day",
    "social_withdrawal",
    "aggressive_in_attack",
    "self_harm_in_attack",
    "impulsive_in_attack",
    "suicide_attempt",
    "suicidal_thoughts_in_attack",
    "can_influence_illness",
    "lifestyle_influences_frequency",
    "behaviour_influences_intensity",
    "can_do_much",
    "too_little_active",
    "suffer_restrictions",
    "mobility_restricted",
    "avoid_new_situations",
    "leisure_possible",
    "hobbies_possible",
    "move_enough",
    "regular_sport",
    "household_manageable",
    "financial_worries",
    "treatment_cost_burden",
    "can_afford_treatment",
]
_CHS_EXCLUDED_ITEMS = {12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33}

_DASS_TOPICS = [
    "s_hard_to_wind_down",
    "a_dry_mouth",
    "d_no_positive_feeling",
    "a_breathing_difficulty",
    "d_no_initiative",
    "s_overreact",
    "a_trembling",
    "s_nervous_energy",
    "a_worried_panic",
    "d_nothing_to_look_forward",
    "s_agitated",
    "s_hard_to_relax",
    "d_downhearted",
    "s_intolerant_of_interruption",
    "a_close_to_panic",
    "d_no_enthusiasm",
    "d_worthless",
    "s_touchy",
    "a_heart_awareness",
    "a_scared",
    "d_life_meaningless",
]
_PCS_TOPICS = [
    "worry_end",
    "cant_go_on",
    "terrible_never_better",
    "awful_overwhelms",
    "cant_stand_it",
    "afraid_worse",
    "think_other_painful_events",
    "want_pain_gone",
    "cant_stop_thinking",
    "how_much_hurts",
    "want_pain_stop",
    "nothing_reduces",
    "something_serious",
]
_FSK_TOPICS = [
    "predictable",
    "cannot_influence",
    "stress_worsens",
    "can_relieve",
    "only_medication_helps",
    "challenge",
    "fight_back",
    "powerless",
    "fate",
    "cannot_act",
    "try_to_forget",
    "worry_future",
    "gave_up_trying",
    "distraction_best",
    "learned_to_live",
]
_HMSE_TOPICS = [
    "relaxation_reduces",
    "can_relieve",
    "prevent_by_triggers",
    "prevent_by_stress_response",
    "control_impact",
    "seem_less_bad",
]
# The CERQ cycles through its nine subscales in item order.
_CERQ_SUBSCALES = [
    "self_blame",
    "acceptance",
    "rumination",
    "positive_refocusing",
    "planning",
    "positive_reappraisal",
    "perspective",
    "catastrophizing",
    "other_blame",
]
_PDI_TOPICS = ["family_home", "recreation", "social", "occupation", "sexual", "self_care", "life_support"]
_SF12_TOPICS = [
    ("general_health", SF12_HEALTH),
    ("moderate_activities", SF12_LIMIT),
    ("climbing_stairs", SF12_LIMIT),
    ("physical_accomplished_less", SF12_FREQUENCY_5),
    ("physical_limited_kind", SF12_FREQUENCY_5),
    ("emotional_accomplished_less", SF12_FREQUENCY_5),
    ("emotional_less_careful", SF12_FREQUENCY_5),
    ("pain_interference", SF12_PAIN),
    ("calm_peaceful", SF12_FREQUENCY_6),
    ("energy", SF12_FREQUENCY_6),
    ("downhearted", SF12_FREQUENCY_6),
    ("social_interference", SF12_FREQUENCY_5),
]
_FREE_TEXT_CODES = [
    "info_text_books_literature",
    "info_text_clinic_rehab",
    "info_text_med_professional",
    "info_text_media_online",
    "info_text_own_profession",
    "info_text_patient_org_selfhelp",
    "info_text_unclear",
    "comorb_text_allergy",
    "comorb_text_autoimmune_inflammatory",
    "comorb_text_cardiovascular",
    "comorb_text_digestive",
    "comorb_text_endocrine_metabolic_other",
    "comorb_text_eye_ear",
    "comorb_text_genitourinary_gynaecological",
    "comorb_text_infection",
    "comorb_text_lymph_vascular_other",
    "comorb_text_musculoskeletal",
    "comorb_text_neurological",
    "comorb_text_not_an_illness",
    "comorb_text_post_viral_fatigue",
    "comorb_text_skin",
    "comorb_text_sleep",
    "comorb_text_thyroid",
    "comorb_text_unclear",
    "psych_text_f20_schizophrenia",
    "psych_text_f3x_mood_uncertain",
    "psych_text_f42_ocd",
    "psych_text_f43_trauma_stress",
    "psych_text_f44_dissociative",
    "psych_text_f50_eating",
    "psych_text_f51_sleep",
    "psych_text_f60_personality",
    "psych_text_f84_autism",
    "psych_text_f90_adhd",
]


def _chs_columns() -> list[Column]:
    """I am declaring the 36 Cluster Headache Scale items with the role of each."""
    columns = []
    for item_number, topic in enumerate(_CHS_TOPICS, start=1):
        role = ROLE_EXCLUDED if item_number in _CHS_EXCLUDED_ITEMS else ROLE_PREDICTOR
        name = f"chs_{item_number:02d}_{topic}"
        columns.append(Column(name=name, block="Cluster Headache Scale", role=role, answers=CHS_AGREEMENT))
    return columns


def _numbered(prefix: str, topics: list[str], width: int) -> list[str]:
    """I am naming the items of one instrument by their item number and topic."""
    return [f"{prefix}_{number:0{width}d}_{topic}" for number, topic in enumerate(topics, start=1)]


def _declare_the_scheme() -> tuple[Column, ...]:
    """I am listing every public column of the mirror in the order of the survey."""
    p, x = ROLE_PREDICTOR, ROLE_EXCLUDED
    cerq_names = [f"cerq_{n:02d}_{_CERQ_SUBSCALES[(n - 1) % 9]}" for n in range(1, 37)]
    sf12 = [
        Column(f"sf12_{n:02d}_{topic}", "SF-12", x, answers)
        for n, (topic, answers) in enumerate(_SF12_TOPICS, 1)
    ]
    columns = [
        Column("respondent_group", "routing", ROLE_COHORT, RESPONDENT_GROUP),
        Column("demo_sex", "demographics", p, SEX),
        Column("demo_age_years", "demographics", p, COUNT),
        Column("demo_town_size", "demographics", p, TOWN_SIZE),
        Column("demo_employment", "demographics", p, EMPLOYMENT),
        *_block(
            "demographics",
            p,
            YES_NO,
            [
                "demo_household_alone",
                "demo_household_partner",
                "demo_household_children",
                "demo_household_parents_inlaw",
                "demo_household_others",
            ],
        ),
        Column("demo_marital_status", "demographics", p, MARITAL_STATUS),
        Column("demo_has_children", "demographics", p, YES_NO),
        Column("demo_education_isced", "demographics", p, EDUCATION_ISCED),
        Column("demo_smoker", "demographics", p, YES_NO),
        *_block(
            "migraine features",
            p,
            YES_NO,
            [
                "mig_feature_unilateral",
                "mig_feature_pulsating",
                "mig_feature_routine_impaired",
                "mig_feature_worse_on_exertion",
                "mig_feature_nausea",
                "mig_feature_photophobia",
                "mig_feature_duration_4h_3d",
            ],
        ),
        *_block(
            "migraine aura",
            p,
            YES_NO,
            [
                "mig_aura_zigzag",
                "mig_aura_visual_loss",
                "mig_aura_tingling",
                "mig_aura_unilateral_weakness",
                "mig_aura_speech",
                "mig_aura_under_60min",
                "mig_aura_none",
            ],
        ),
        Column("mig_attacks_4wk", "migraine frequency", p, COUNT),
        Column("mig_days_per_month", "migraine frequency", p, DAYS_IN_MONTH),
        Column("hx_duration", "headache history", p, DURATION),
        Column("tx_daily_preventive", "treatment", p, YES_NO),
        Column("hx_diagnosed_by", "headache history", p, DIAGNOSED_BY),
        Column("tx_acute_med_10plus_days", "treatment", p, YES_NO),
        Column("tx_acute_med_days_4wk", "treatment", p, DAYS_IN_4_WEEKS),
        Column("hx_mostly_continuous", "headache history", p, YES_NO),
        *_block(
            "information",
            p,
            YES_NO,
            [
                "info_none",
                "info_internet",
                "info_magazines",
                "info_social_circle",
                "info_informed_treatment",
            ],
        ),
        Column("info_trigger_education", "information", p, QUALITY),
        *_block(
            "MIDAS",
            x,
            DAYS_IN_3_MONTHS,
            [
                "midas_1_work_missed",
                "midas_2_work_halved",
                "midas_3_housework_missed",
                "midas_4_housework_halved",
                "midas_5_leisure_missed",
            ],
        ),
        # One cohort patient answered 93 days, one more than three months hold. The mirror keeps every
        # whole number as written for this question, and the scheme declares it a count without a bound.
        Column("midas_a_headache_days_3mo", "MIDAS", p, COUNT),
        Column("midas_b_pain_intensity", "MIDAS", p, PAIN_0_TO_10),
        *_chs_columns(),
        *_block(
            "Pain Disability Index",
            ROLE_OUTCOME,
            PDI_ITEM,
            [f"pdi_{n}_{t}" for n, t in enumerate(_PDI_TOPICS, 1)],
        ),
        *_block(
            "comorbidity",
            p,
            YES_NO,
            [
                "comorb_none",
                "comorb_hypertension",
                "comorb_diabetes",
                "comorb_cancer",
                "comorb_further_pain",
                "comorb_lung",
            ],
        ),
        *_block(
            "mental illness",
            p,
            YES_NO,
            [
                "psych_diagnosed",
                "psych_diagnosed_dont_know",
                "psych_depression",
                "psych_anxiety",
                "psych_addiction",
                "psych_medication_dependence",
                "psych_unknown_type",
            ],
        ),
        Column("psych_in_treatment", "mental illness", p, MENTAL_HEALTH_TREATMENT),
        *_block("DASS-21", p, DASS_FREQUENCY, _numbered("dass", _DASS_TOPICS, 2)),
        Column("work_days_missed_3mo", "work and disability", x, DAYS_IN_3_MONTHS),
        Column("work_can_recover", "social situation", p, YES_NO),
        Column("disab_degree_recognised", "work and disability", x, YES_NO),
        Column("disab_degree", "work and disability", x, PERCENT),
        Column("disab_degree_headache", "work and disability", x, PERCENT),
        Column("disab_reduced_earning_pension", "work and disability", x, PENSION),
        Column("disab_private_pension", "work and disability", x, YES_NO),
        Column("satisfied_physical_capacity", "work and disability", x, YES_NO),
        Column("satisfied_mental_state", "social situation", p, YES_NO),
        Column("family_informed", "social situation", p, YES_NO),
        Column("family_understanding", "social situation", p, QUALITY),
        Column("childcare_secured", "social situation", p, YES_NO),
        Column("colleagues_understanding", "social situation", p, QUALITY),
        Column("colleagues_not_working", "social situation", p, YES_NO),
        Column("confidence_handling", "social situation", p, CONFIDENCE),
        Column("illness_under_control", "social situation", p, YES_NO),
        *_block(
            "suicidality",
            p,
            YES_NO,
            ["suicid_better_dead_12mo", "suicid_ideation_12mo", "suicid_attempt_12mo"],
        ),
        Column("sleep_insomnia", "sleep", p, YES_NO),
        Column("sleep_quality_4wk", "sleep", p, SLEEP_QUALITY),
        *_block("HMSE-G-SF", p, HMSE_AGREEMENT, [f"hmse_{n}_{t}" for n, t in enumerate(_HMSE_TOPICS, 1)]),
        *sf12,
        *_block("PCS", p, PCS_FREQUENCY, _numbered("pcs", _PCS_TOPICS, 2)),
        *_block("FSK", p, FSK_AGREEMENT, _numbered("fsk", _FSK_TOPICS, 2)),
        *_block("CERQ", p, CERQ_AGREEMENT, cerq_names),
        *_block("free-text codes", p, YES_NO, _FREE_TEXT_CODES),
    ]
    return tuple(columns)


SCHEME: tuple[Column, ...] = _declare_the_scheme()
SCHEME_BY_NAME: dict[str, Column] = {column.name: column for column in SCHEME}
OUTCOME_ITEMS: tuple[str, ...] = tuple(column.name for column in SCHEME if column.role == ROLE_OUTCOME)
