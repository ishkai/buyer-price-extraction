import argparse
import json
import re

from pathlib import Path
from decimal import Decimal, InvalidOperation

import joblib
import numpy as np
import pandas as pd
import torch

from torch import nn
from catboost import CatBoostClassifier

from transformers import (
    AutoTokenizer,
    BertConfig,
    BertModel,
    BertPreTrainedModel
)

from transformers.modeling_outputs import SequenceClassifierOutput

PRICE_PATTERN_B1 = re.compile(
    r"(?<!\w)"
    r"(?P<number>"
    r"(?:[0-9]+(?:[ \u00a0\u202f][0-9]{3})+|[0-9]+)"
    r"(?:[.,][0-9]+)*"
    r")"
    r"(?:[ \t\u00a0\u202f]*(?P<scale>"
    r"тысяч(?:а|и|у|ей)?|тыс|тыщ|тыч|"
    r"миллион(?:а|ов)?|млн|мил|лям(?:а|ов)?|"
    r"т\.?|к|k"
    r"))?"
    r"(?:[ \t\u00a0\u202f]*(?P<currency>"
    r"руб(?:лей|ля|ль)?|р|₽"
    r"))?"
    r"(?!\w)",
    re.IGNORECASE
)

PRICE_PATTERN_B12 = re.compile(
    PRICE_PATTERN_B1.pattern.removesuffix(r"(?!\w)")
    + r"(?:(?!\w)|(?=(?:"
    r"заберу|возьму|куплю|"
    r"продадите|отдадите|"
    r"продашь|отдашь|будет"
    r")\b))",
    PRICE_PATTERN_B1.flags
)

PLACEHOLDER_PATTERN = re.compile(r"<[^<>]+>")

PRICE_PATTERN_V21 = re.compile(
    PRICE_PATTERN_B12.pattern
    .replace(
        r"(?<!\w)",
        r"(?:(?<!\w)|(?<=(?<!\w)за)|"
        r"(?<=(?<!\w)до)|(?<=(?<!\w)от))",
        1
    )
    .replace(
        r"отдашь|будет",
        r"отдашь|будет|"
        r"если|готов(?:а|ы)?|"
        r"могу|можем|наличкой|наличными",
        1
    ),
    PRICE_PATTERN_B12.flags
)

PRICE_PATTERN_V22 = re.compile(
    r"(?:" + PRICE_PATTERN_V21.pattern + r")"
    r"(?:(?<=руб)\.|(?<=р)\.|(?<=тыс)\.|"
    r"(?<=т)\.|(?<=млн)\.|(?<=мил)\.|(?<=млрд)\.)?",
    PRICE_PATTERN_V21.flags
)


def parse_price_b1(match):
    number = re.sub(
        r"[ \u00a0\u202f]", "",
        match.group("number")
    )

    scale = (match.group("scale") or "").lower()

    if not scale and re.fullmatch(
        r"[0-9]{1,3}(?:[.,][0-9]{3})+",
        number
    ):
        number = re.sub(r"[.,]", "", number)
    else:
        number = number.replace(",", ".")

    try:
        value = Decimal(number)
    except InvalidOperation:
        return None

    if scale.startswith(("к", "k", "тыс", "тыщ", "тыч")) \
        or scale in ("т", "т."):
        value *= 1_000

    elif scale.startswith(("млн", "мил", "лям")):
        value *= 1_000_000

    return value


def extract_candidate_details(
    messages,
    pattern=PRICE_PATTERN_B12,
    context_size=80
):
    candidates = []

    for message in messages:
        if message["side"]:
            continue

        text = message["text"]

        placeholders = [
            m.span()
            for m in PLACEHOLDER_PATTERN.finditer(text)
        ]

        for match in pattern.finditer(text):
            start, end = match.span()

            if any(
                start < right and end > left
                for left, right in placeholders
            ):
                continue

            value = parse_price_b1(match)

            if value is None:
                continue

            left = text[max(0, start - context_size):start]
            right = text[end:end + context_size]

            candidates.append({
                "candidate": match.group(),
                "value": float(value),
                "context": left + " PRICE " + right
            })

    return candidates

NUMBER_WORDS = {
    "один": 1,
    "одна": 1,
    "одну": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "полтора": 1.5,
    "полторы": 1.5
}

SINGLE_AMOUNT_WORDS = {
    "тысяча": 1000,
    "тысячу": 1000,
    "тыща": 1000,
    "тыщу": 1000,
    "миллион": 1_000_000,
    "лям": 1_000_000,
    "полмиллиона": 500_000,
    "полтысячи": 500,
    "полтыщи": 500
}

number_words_pattern = "|".join(
    sorted(NUMBER_WORDS, key=len, reverse=True)
)

tens_pattern = "|".join(
    word for word, value in NUMBER_WORDS.items()
    if value >= 20
)

units_pattern = "|".join(
    word for word, value in NUMBER_WORDS.items()
    if value in range(1, 10)
)

single_amount_pattern = "|".join(
    sorted(SINGLE_AMOUNT_WORDS, key=len, reverse=True)
)

WRITTEN_PRICE_PATTERN = re.compile(
    rf"\b(?:"
    rf"(?P<number>"
    rf"(?:{tens_pattern})\s+(?:{units_pattern})"
    rf"|{number_words_pattern}"
    rf")\s+"
    rf"(?P<scale>"
    rf"тысяч(?:а|и|у)?"
    rf"|тыщ(?:а|и|у)?"
    rf"|миллион(?:а|ов)?"
    rf"|лям(?:а|ов)?"
    rf")"
    rf"|(?P<single>{single_amount_pattern})"
    rf")\b",
    re.IGNORECASE
)


def parse_written_price(match):
    if match.group("single"):
        return SINGLE_AMOUNT_WORDS[
            match.group("single").lower()
        ]

    number = match.group("number").lower()
    scale = match.group("scale").lower()

    value = sum(
        NUMBER_WORDS[word]
        for word in number.split()
    )

    multiplier = (
        1000
        if scale.startswith(("тысяч", "тыщ"))
        else 1_000_000
    )

    return value * multiplier


def find_written_prices(text):
    for match in WRITTEN_PRICE_PATTERN.finditer(text):
        if match.group("single"):
            before = text[:match.start()]

            if re.search(r"\d\s*$", before):
                continue

        yield match


def extract_written_candidates(messages, context_size=80):
    candidates = []

    for message in messages:
        if message["side"]:
            continue

        text = message["text"]

        if not isinstance(text, str):
            continue

        masked = re.sub(
            PLACEHOLDER_PATTERN,
            lambda m: " " * len(m.group()),
            text
        )

        for match in find_written_prices(masked):
            start, end = match.span()

            left = masked[
                max(0, start - context_size):start
            ]

            right = masked[
                end:end + context_size
            ]

            candidates.append({
                "candidate": text[start:end],
                "value": float(parse_written_price(match)),
                "context": left + " PRICE " + right
            })

    return candidates

CANDIDATE_COLUMNS = [
    "row_id",
    "chat_id",
    "vertical",
    "candidate",
    "value",
    "context"
]


def build_candidate_dataset(df, pattern=PRICE_PATTERN_B12):
    rows = []

    for row_id, row in enumerate(df.itertuples(index=False)):
        candidates = extract_candidate_details(
            row.messages,
            pattern
        )

        for candidate in candidates:
            rows.append({
                "row_id": row_id,
                "chat_id": row.chat_id,
                "vertical": row.vertical,
                **candidate
            })

    return pd.DataFrame(
        rows,
        columns=CANDIDATE_COLUMNS
    )


def build_written_candidate_dataset(df):
    rows = []

    for row_id, row in enumerate(df.itertuples(index=False)):
        candidates = extract_written_candidates(
            row.messages
        )

        for candidate in candidates:
            rows.append({
                "row_id": row_id,
                "chat_id": row.chat_id,
                "vertical": row.vertical,
                **candidate
            })

    return pd.DataFrame(
        rows,
        columns=CANDIDATE_COLUMNS
    )


def merge_candidate_variants(base, extended):
    keys = ["row_id", "candidate", "context"]

    existing = base[keys].drop_duplicates()

    additional = extended.merge(
        existing,
        on=keys,
        how="left",
        indicator=True
    )

    additional = additional.loc[
        additional["_merge"] == "left_only"
    ].drop(columns="_merge")

    return pd.concat(
        [base, additional],
        ignore_index=True
    )


def build_candidate_dataset_v23(df):
    candidates_v21 = build_candidate_dataset(
        df,
        PRICE_PATTERN_V21
    )

    candidates_v22 = build_candidate_dataset(
        df,
        PRICE_PATTERN_V22
    )

    candidates_v221 = merge_candidate_variants(
        candidates_v21,
        candidates_v22
    )

    written_candidates = build_written_candidate_dataset(df)

    return merge_candidate_variants(
        candidates_v221,
        written_candidates
    )

numerical_features = [
    "log_value",
    "relative_value",
    "is_max_value"
]

features_lr = [
    "context",
    "vertical",
    *numerical_features
]


def add_numerical_features(candidates):
    df = candidates.copy()

    max_values = df.groupby("row_id")[
        "value"
    ].transform("max")

    df["log_value"] = np.log1p(df["value"])

    df["relative_value"] = (
        df["value"] / max_values.replace(0, np.nan)
    ).fillna(0)

    df["is_max_value"] = (
        df["value"] == max_values
    ).astype(int)

    return df

def add_dialogue_features(candidates, dialogues):
    df = candidates.copy()

    df["candidate_count"] = (
        df.groupby("row_id")["candidate"]
        .transform("size")
    )

    df["repeat_count"] = (
        df.groupby(["row_id", "candidate"])["candidate"]
        .transform("size")
    )

    message_counts = dialogues["messages"].apply(len)

    df["message_count"] = df["row_id"].map(
        dict(enumerate(message_counts))
    )

    positions = []

    for row_id, messages in enumerate(dialogues["messages"]):
        for message_idx, message in enumerate(messages):

            for candidate in extract_candidate_details([message]):
                positions.append((
                    row_id,
                    candidate["candidate"],
                    message_idx / max(1, len(messages) - 1)
                ))

    expected = list(
        df[["row_id", "candidate"]]
        .itertuples(index=False, name=None)
    )

    assert expected == [
        (row_id, candidate)
        for row_id, candidate, position in positions
    ]

    df["message_position"] = [
        position
        for row_id, candidate, position in positions
    ]

    return df

def add_text_features(candidates):
    df = candidates.copy()

    rows = []

    for context in df["context"]:
        left, _, right = context.partition(" PRICE ")

        left = left[-40:]
        right = right[:40]

        local = left + " PRICE " + right

        features = {
            "has_question": int("?" in context),

            "only_price": int(
                not left.strip(" \t\n.,!?")
                and not right.strip(" \t\n.,!?")
            ),

            "offer_before": int(bool(re.search(
                r"\b(?:за|до|максимум|готов|готова)\s*$",
                left, re.I
            ))),

            "offer_after": int(bool(re.search(
                r"^\s*[, ]*\s*(?:заберу|возьму|куплю|"
                r"отдадите|продадите|отдашь|продашь)",
                right, re.I
            ))),

            "budget_context": int(bool(re.search(
                r"бюджет|максимум|располагаю|"
                r"могу себе позволить|на руках",
                local, re.I
            ))),

            "reject_context": int(bool(re.search(
                r"дорого|не потяну|не устраивает|"
                r"не готов|не могу",
                local, re.I
            ))),

            "non_price_after": int(bool(re.search(
                r"^\s*(?:лет|год[а-яё]*|кг|см|мм|"
                r"км|шт|час[а-яё]*|метр[а-яё]*)\b",
                right, re.I
            ))),

            "exchange_context": int(bool(re.search(
                r"обмен|доплат",
                local, re.I
            ))),

            "delivery_context": int(bool(re.search(
                r"доставк|пересыл",
                local, re.I
            ))),

            "discount_context": int(bool(re.search(
                r"скидк|скинете|скинуть|уступите",
                local, re.I
            )))
        }

        rows.append(features)

    return pd.concat(
        [
            df,
            pd.DataFrame(rows, index=df.index)
        ],
        axis=1
    )

class BertWithNumericalFeatures(BertPreTrainedModel):

    def __init__(self, config):
        super().__init__(config)

        self.bert = BertModel(config)

        self.dropout = nn.Dropout(
            config.hidden_dropout_prob
        )

        self.classifier = nn.Linear(
            config.hidden_size + 3,
            config.num_labels
        )

        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        numerical_features=None,
        labels=None
    ):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        text_features = self.dropout(
            outputs.pooler_output
        )

        numerical_features = numerical_features.to(
            dtype=text_features.dtype
        )

        combined_features = torch.cat(
            [text_features, numerical_features],
            dim=1
        )

        logits = self.classifier(combined_features)

        loss = None

        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits,
                labels
            )

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits
        )

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

MAX_LENGTH = 128

_artifacts_loaded = False


def load_artifacts():
    """Загрузить модели при первом вызове инференса, а не при импорте модуля."""
    global config, model_m17, model_m51, model_m23, tokenizer
    global scaler_m31, bert_config, model_m32, _artifacts_loaded

    if _artifacts_loaded:
        return

    with open(
        ARTIFACTS_DIR / "config.json",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    model_m17 = joblib.load(
        ARTIFACTS_DIR / "m17.joblib"
    )

    model_m51 = joblib.load(
        ARTIFACTS_DIR / "m51.joblib"
    )

    model_m23 = CatBoostClassifier()

    model_m23.load_model(
        str(ARTIFACTS_DIR / "m23.cbm")
    )

    tokenizer = AutoTokenizer.from_pretrained(
        ARTIFACTS_DIR / "m32_tokenizer",
        local_files_only=True
    )

    scaler_m31 = joblib.load(
        ARTIFACTS_DIR / "m32_scaler.joblib"
    )

    bert_config = BertConfig.from_pretrained(
        ARTIFACTS_DIR / "m32_config",
        local_files_only=True
    )

    model_m32 = BertWithNumericalFeatures(
        bert_config
    )

    model_m32.load_state_dict(
        torch.load(
            ARTIFACTS_DIR / "m32.pt",
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    model_m32.to(DEVICE)
    model_m32.eval()
    _artifacts_loaded = True


@torch.inference_mode()
def predict_rubert(candidates, batch_size=32):
    load_artifacts()
    numerical = scaler_m31.transform(
        candidates[numerical_features]
    ).astype(np.float32)

    texts = [
        text.encode(
            "utf-8", errors="replace"
        ).decode("utf-8")
        for text in candidates["context"]
    ]

    probabilities = []

    for start in range(0, len(candidates), batch_size):
        end = start + batch_size

        batch = tokenizer(
            texts[start:end],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt"
        )

        batch = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        batch["numerical_features"] = torch.tensor(
            numerical[start:end],
            dtype=torch.float32,
            device=DEVICE
        )

        logits = model_m32(**batch).logits

        probs = torch.softmax(
            logits,
            dim=1
        )[:, 1]

        probabilities.extend(
            probs.cpu().numpy()
        )

    return np.asarray(probabilities)

def select_predictions_by_vertical(df, candidates, thresholds):
    predictions = np.full(
        len(df),
        "NONE",
        dtype=object
    )

    if candidates.empty:
        return predictions

    best_indices = candidates.groupby(
        "row_id"
    )["probability"].idxmax()

    best = candidates.loc[best_indices].copy()

    best["threshold"] = best["vertical"].map(thresholds)

    assert best["threshold"].notna().all()

    accepted = best[
        best["probability"] >= best["threshold"]
    ]

    predictions[
        accepted["row_id"].to_numpy()
    ] = accepted["candidate"].to_numpy()

    return predictions


def get_additional_candidates(old, new):
    keys = ["row_id", "candidate"]

    old_keys = pd.MultiIndex.from_frame(
        old[keys].astype(str)
    )

    new_keys = pd.MultiIndex.from_frame(
        new[keys].astype(str)
    )

    return new.loc[
        ~new_keys.isin(old_keys)
    ].copy()


def select_with_fallback(
    df,
    primary,
    additional,
    primary_thresholds,
    fallback_threshold
):
    accepted_primary = primary[
        primary["probability"]
        >= primary["vertical"].map(primary_thresholds)
    ].copy()

    accepted_ids = accepted_primary["row_id"].unique()

    accepted_fallback = additional[
        ~additional["row_id"].isin(accepted_ids)
        & (additional["probability"] >= fallback_threshold)
    ].copy()

    combined = pd.concat(
        [accepted_primary, accepted_fallback],
        ignore_index=True
    )

    predictions = select_predictions_by_vertical(
        df,
        combined,
        {
            vertical: 0.0
            for vertical in primary_thresholds
        }
    )

    return predictions, accepted_fallback

def predict(df):
    load_artifacts()
    primary = add_numerical_features(
        build_candidate_dataset(df)
    )

    if not primary.empty:
        p_m17 = model_m17.predict_proba(
            primary[features_lr]
        )[:, 1]

        catboost_candidates = add_dialogue_features(
            primary,
            df
        )

        catboost_candidates = add_text_features(
            catboost_candidates
        )

        p_m23 = model_m23.predict_proba(
            catboost_candidates[
                model_m23.feature_names_
            ]
        )[:, 1]

        p_m32 = predict_rubert(primary)

        weights = np.array([
            config["weights"]["m17"],
            config["weights"]["m23"],
            config["weights"]["m32"]
        ])

        primary["probability"] = (
            np.column_stack([
                p_m17,
                p_m23,
                p_m32
            ]) @ weights
        )

    else:
        primary["probability"] = np.empty(0)

    extended = add_numerical_features(
        build_candidate_dataset_v23(df)
    )

    additional = get_additional_candidates(
        primary,
        extended
    )

    if not additional.empty:
        additional["probability"] = model_m51.predict_proba(
            additional[features_lr]
        )[:, 1]

    else:
        additional["probability"] = np.empty(0)

    predictions, accepted_fallback = select_with_fallback(
        df,
        primary,
        additional,
        config["thresholds"],
        config["fallback_threshold"]
    )

    print("Primary candidates:", len(primary))
    print("Additional candidates:", len(additional))

    print(
        "Fallback dialogues:",
        accepted_fallback["row_id"].nunique()
    )

    return predictions

def exact_f1(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    assert y_true.shape == y_pred.shape

    T = np.sum(y_true != "NONE")
    P = np.sum(y_pred != "NONE")

    C = np.sum(
        (y_true == y_pred) & (y_true != "NONE")
    )

    return 2 * C / (P + T) if P + T > 0 else 0.0


def evaluate(df, predictions):
    results = df[["vertical", "target"]].copy()

    assert len(results) == len(predictions)

    results["prediction"] = np.asarray(predictions)

    scores = {}

    for vertical in ["Goods", "Transport", "Realty", "Services"]:
        group = results[results["vertical"] == vertical]

        scores[vertical] = exact_f1(
            group["target"],
            group["prediction"]
        )

    scores["macro_f1"] = np.mean(
        list(scores.values())
    )

    return pd.Series(scores)

def label_candidates(df, candidates):
    """Разметить кандидатов по эталонной строке; при инференсе не используется."""
    result = candidates.copy()
    targets = df["target"].to_numpy()[
        result["row_id"].to_numpy(dtype=int)
    ]

    result["label"] = (
        (targets != "NONE")
        & (targets == result["candidate"].to_numpy())
    ).astype(int)
    return result


def build_training_candidates(df, pattern=PRICE_PATTERN_B12):
    return label_candidates(df, build_candidate_dataset(df, pattern))


def build_training_written_candidates(df):
    return label_candidates(df, build_written_candidate_dataset(df))


def build_training_candidates_v23(df):
    return label_candidates(df, build_candidate_dataset_v23(df))


def extract_candidates_b12(messages):
    candidates = []

    for message in messages:
        if message["side"]:
            continue

        text = message["text"]

        placeholders = [
            m.span()
            for m in PLACEHOLDER_PATTERN.finditer(text)
        ]

        for match in PRICE_PATTERN_B12.finditer(text):
            start, end = match.span()

            if any(
                start < right and end > left
                for left, right in placeholders
            ):
                continue

            value = parse_price_b1(match)

            if value is not None:
                candidates.append((match.group(), value))

    return candidates


def predict_baseline_b12(messages):
    candidates = extract_candidates_b12(messages)

    if not candidates:
        return "NONE"

    return max(candidates, key=lambda x: x[1])[0]


def select_predictions(df, candidates, threshold=0.5):
    predictions = np.full(
        len(df),
        "NONE",
        dtype=object
    )

    best_indices = candidates.groupby(
        "row_id"
    )["probability"].idxmax()

    best = candidates.loc[best_indices]

    accepted = best[
        best["probability"] >= threshold
    ]

    predictions[
        accepted["row_id"].to_numpy()
    ] = accepted["candidate"].to_numpy()

    return predictions


def error_analysis(df, predictions):
    results = df[["chat_id", "vertical", "target"]].copy()

    results["prediction"] = np.asarray(predictions)

    target = results["target"]
    pred = results["prediction"]

    results["error_type"] = np.select(
        [
            (target == "NONE") & (pred == "NONE"),
            (target == pred) & (target != "NONE"),
            (target == "NONE") & (pred != "NONE"),
            (target != "NONE") & (pred == "NONE")
        ],
        [
            "Correct NONE",
            "Correct price",
            "False positive",
            "Missed price"
        ],
        default="Wrong price"
    )

    return pd.crosstab(
        results["vertical"],
        results["error_type"]
    )


def tune_thresholds(df, candidates):
    rows = []

    for threshold in np.arange(0.05, 1.0, 0.05):
        predictions = select_predictions(
            df,
            candidates,
            threshold
        )

        scores = evaluate(df, predictions)

        rows.append({
            "threshold": threshold,
            **scores.to_dict()
        })

    results = pd.DataFrame(rows)

    thresholds = {
        vertical: results.loc[
            results[vertical].idxmax(),
            "threshold"
        ]
        for vertical in verticals
    }

    return thresholds, results


def top1_recall(df, candidates):
    predictions = select_predictions(
        df,
        candidates,
        threshold=0.0
    )

    target = df["target"].to_numpy()
    positive = target != "NONE"

    correct = (predictions == target) & positive

    return correct.sum() / positive.sum()


def top1_recall_by_vertical(df, candidates):
    predictions = select_predictions(
        df,
        candidates,
        threshold=0.0
    )

    results = df[["vertical", "target"]].copy()

    results["prediction"] = predictions

    positive = results[
        results["target"] != "NONE"
    ].copy()

    positive["correct"] = (
        positive["target"] == positive["prediction"]
    )

    return positive.groupby("vertical")["correct"].mean()


verticals = ["Goods", "Transport", "Realty", "Services"]

ENSEMBLE_DIR = Path(__file__).resolve().parent / "outputs" / "ensemble"


def export_predictions(
    name,
    calibration_candidates,
    val_candidates,
    thresholds
):
    ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)

    columns = [
        "row_id",
        "chat_id",
        "vertical",
        "candidate",
        "value",
        "label",
        "probability"
    ]

    def prepare(candidates):
        result = candidates[columns].copy()

        result["context_hash"] = pd.util.hash_pandas_object(
            candidates["context"],
            index=False
        ).to_numpy()

        return result.reset_index(drop=True)

    result = {
        "calibration": prepare(calibration_candidates),
        "val": prepare(val_candidates),
        "thresholds": dict(thresholds)
    }

    path = ENSEMBLE_DIR / f"{name}.pkl"

    pd.to_pickle(result, path)

    print(path.resolve())
    print("Calibration:", len(result["calibration"]))
    print("Validation:", len(result["val"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input")
    parser.add_argument("output")

    args = parser.parse_args()

    df = pd.read_csv(
        args.input,
        dtype=str,
        keep_default_na=False
    )

    df["messages"] = df["payload"].apply(json.loads)

    print("Device:", DEVICE)
    print("Dialogues:", len(df))

    predictions = predict(df)

    if "target" in df.columns:
        print()
        print(evaluate(df, predictions))

    submission = pd.DataFrame({
        "chat_id": df["chat_id"],
        "target_price": predictions
    })

    assert len(submission) == len(df)
    assert submission["chat_id"].is_unique
    assert submission["target_price"].notna().all()
    assert submission["target_price"].ne("").all()

    submission.to_csv(
        args.output,
        index=False,
        encoding="utf-8"
    )

    print("Saved:", args.output)