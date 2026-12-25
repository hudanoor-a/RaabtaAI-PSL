"""Recognition, closed-set sentence and Urdu text metrics.

Pipeline position: training (validation WER), evaluation reports.

WER = (substitutions + deletions + insertions) / reference glosses, CORPUS level: edit counts are summed over
clips, never averaged per clip. WER can exceed 1.0 (insertions) and is not capped. Reference glosses are the
original strings, so out-of-vocabulary references count as errors.

Closed-set sentence metrics count rejected and failed inputs: end-to-end accuracy divides by ALL intended inputs.

Urdu text metrics compare the selected verified sentence with the reference. Because outputs are RETRIEVED from a
fixed bank, chrF/BLEU/ROUGE-L are not evidence of generative translation ability. Normalisation for metrics
(normalise_urdu_text_for_metrics): Unicode NFC, collapse whitespace, strip; no character is removed. BLEU uses
whitespace tokens after that normalisation (4-gram, brevity penalty, add-one smoothing for n > 1 at corpus level).
chrF: character n-grams n = 1..6 (spaces removed), beta = 2. ROUGE-L: LCS F1 over whitespace tokens.
"""

from __future__ import annotations

import math
import random
import unicodedata
from collections import Counter, defaultdict

import numpy as np


def align_sequences(reference: list[str], hypothesis: list[str], *, edits: list | None = None) -> dict:
    """Levenshtein alignment counts (substitutions, deletions, insertions, matches). Optionally append ordered token pairs with None for gaps."""
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    cost = np.zeros((rows, columns), dtype=np.int32)
    cost[:, 0] = np.arange(rows)
    cost[0, :] = np.arange(columns)
    for row in range(1, rows):
        for column in range(1, columns):
            substitution = cost[row - 1, column - 1] + (reference[row - 1] != hypothesis[column - 1])
            cost[row, column] = min(substitution, cost[row - 1, column] + 1, cost[row, column - 1] + 1)
    counts = {"substitutions": 0, "deletions": 0, "insertions": 0, "matches": 0}
    row, column = rows - 1, columns - 1
    pairs = []
    while row > 0 or column > 0:
        if row > 0 and column > 0 and cost[row, column] == cost[row - 1, column - 1] + (reference[row - 1] != hypothesis[column - 1]):
            counts["matches" if reference[row - 1] == hypothesis[column - 1] else "substitutions"] += 1
            if edits is not None:
                pairs.append((reference[row - 1], hypothesis[column - 1]))
            row, column = row - 1, column - 1
        elif row > 0 and cost[row, column] == cost[row - 1, column] + 1:
            if edits is not None:
                pairs.append((reference[row - 1], None))
            counts["deletions"] += 1
            row -= 1
        else:
            if edits is not None:
                pairs.append((None, hypothesis[column - 1]))
            counts["insertions"] += 1
            column -= 1
    if edits is not None:
        edits.extend(reversed(pairs))
    counts["reference_length"] = len(reference)
    return counts


def compute_corpus_word_error_rate(references: list[list[str]], hypotheses: list[list[str]]) -> dict:
    totals = Counter()
    exact = 0
    for reference, hypothesis in zip(references, hypotheses):
        totals.update(align_sequences(list(reference), list(hypothesis)))
        exact += list(reference) == list(hypothesis)
    errors = totals["substitutions"] + totals["deletions"] + totals["insertions"]
    return {"word_error_rate": round(errors / totals["reference_length"], 6) if totals["reference_length"] else None,
            "substitutions": totals["substitutions"], "deletions": totals["deletions"], "insertions": totals["insertions"],
            "reference_glosses": totals["reference_length"], "sequences": len(references),
            "exact_gloss_sequence_accuracy": round(exact / len(references), 6) if references else None}


def compute_grouped_word_error_rate(rows: list[dict], group_key: str) -> dict:
    groups = defaultdict(lambda: ([], []))
    for row in rows:
        references, hypotheses = groups[row[group_key]]
        references.append(row["reference_glosses"])
        hypotheses.append(row["predicted_glosses"])
    return {str(group): compute_corpus_word_error_rate(*values) for group, values in sorted(groups.items(), key=lambda item: str(item[0]))}


def bootstrap_signer_word_error_rate(rows: list[dict], repetitions: int = 1000, seed: int = 20261125) -> dict | None:
    """95% percentile interval of corpus WER when SIGNERS are resampled with replacement."""
    by_signer = defaultdict(list)
    for row in rows:
        by_signer[row["signer_id"]].append(row)
    signers = sorted(by_signer)
    if len(signers) < 2:
        return None
    generator = random.Random(seed)
    values = []
    for _ in range(repetitions):
        sample = [row for signer in (generator.choice(signers) for _ in signers) for row in by_signer[signer]]
        result = compute_corpus_word_error_rate([r["reference_glosses"] for r in sample], [r["predicted_glosses"] for r in sample])
        if result["word_error_rate"] is not None:
            values.append(result["word_error_rate"])
    return {"signers": len(signers), "repetitions": repetitions, "lower_2_5": round(float(np.percentile(values, 2.5)), 6),
            "upper_97_5": round(float(np.percentile(values, 97.5)), 6), "unit": "signer-level bootstrap of corpus WER"}


def compute_sentence_metrics(rows: list[dict]) -> dict:
    """rows: reference_sentence_id, predicted_sentence_id (None when rejected or failed), ranked_sentence_ids, status."""
    total = len(rows)
    accepted = [row for row in rows if row.get("status") == "accepted"]
    correct = [row for row in accepted if row["predicted_sentence_id"] == row["reference_sentence_id"]]
    top3 = [row for row in rows if row["reference_sentence_id"] in (row.get("ranked_sentence_ids") or [])[:3]]
    classes = sorted({str(row["reference_sentence_id"]) for row in rows} | {str(r["predicted_sentence_id"]) for r in accepted})
    per_class, f1_values, weighted, support_total = {}, [], 0.0, 0
    for label in classes:
        predicted = sum(str(row.get("predicted_sentence_id")) == label for row in accepted)
        actual = sum(str(row["reference_sentence_id"]) == label for row in rows)
        hits = sum(str(row.get("predicted_sentence_id")) == label and str(row["reference_sentence_id"]) == label for row in accepted)
        precision = hits / predicted if predicted else 0.0
        recall = hits / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": round(precision, 6), "recall": round(recall, 6), "f1": round(f1, 6), "support": actual}
        if actual:
            f1_values.append(f1)
            weighted += f1 * actual
            support_total += actual
    return {"intended_inputs": total, "accepted": len(accepted), "rejected_or_failed": total - len(accepted),
            "end_to_end_sentence_accuracy": round(len(correct) / total, 6) if total else None,
            "accuracy_among_accepted": round(len(correct) / len(accepted), 6) if accepted else None,
            "rejection_rate": round((total - len(accepted)) / total, 6) if total else None,
            "coverage": round(len(accepted) / total, 6) if total else None,
            "top_3_sentence_accuracy": round(len(top3) / total, 6) if total else None,
            "macro_f1": round(float(np.mean(f1_values)), 6) if f1_values else None,
            "weighted_f1": round(weighted / support_total, 6) if support_total else None, "per_sentence": per_class}


def build_confusion_matrix(rows: list[dict]) -> tuple[list[str], list[list[int]]]:
    """Rows = reference sentence, columns = predicted sentence plus 'rejected'."""
    references = sorted({str(row["reference_sentence_id"]) for row in rows})
    columns = sorted(references + [str(r["predicted_sentence_id"]) for r in rows if r.get("predicted_sentence_id") is not None
                                   and str(r["predicted_sentence_id"]) not in references]) + ["rejected"]
    index = {label: position for position, label in enumerate(columns)}
    matrix = [[0] * len(columns) for _ in references]
    for row in rows:
        predicted = "rejected" if row.get("status") != "accepted" else str(row["predicted_sentence_id"])
        matrix[references.index(str(row["reference_sentence_id"]))][index[predicted]] += 1
    return columns, [[label] + values for label, values in zip(references, matrix)]


def normalise_urdu_text_for_metrics(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def compute_character_f_score(references: list[str], hypotheses: list[str], maximum_order: int = 6, beta: float = 2.0) -> float | None:
    precisions, recalls = [], []
    for order in range(1, maximum_order + 1):
        matched = hypothesis_total = reference_total = 0
        for reference, hypothesis in zip(references, hypotheses):
            reference_text = normalise_urdu_text_for_metrics(reference).replace(" ", "")
            hypothesis_text = normalise_urdu_text_for_metrics(hypothesis).replace(" ", "")
            reference_grams = Counter(reference_text[i:i + order] for i in range(len(reference_text) - order + 1))
            hypothesis_grams = Counter(hypothesis_text[i:i + order] for i in range(len(hypothesis_text) - order + 1))
            matched += sum((reference_grams & hypothesis_grams).values())
            hypothesis_total += sum(hypothesis_grams.values())
            reference_total += sum(reference_grams.values())
        if hypothesis_total and reference_total:
            precisions.append(matched / hypothesis_total)
            recalls.append(matched / reference_total)
    if not precisions:
        return None
    precision, recall = float(np.mean(precisions)), float(np.mean(recalls))
    if precision + recall == 0:
        return 0.0
    return round(100 * (1 + beta ** 2) * precision * recall / (beta ** 2 * precision + recall), 4)


def compute_bleu(references: list[str], hypotheses: list[str], maximum_order: int = 4) -> float | None:
    matches, totals = [0] * maximum_order, [0] * maximum_order
    hypothesis_length = reference_length = 0
    for reference, hypothesis in zip(references, hypotheses):
        reference_tokens = normalise_urdu_text_for_metrics(reference).split()
        hypothesis_tokens = normalise_urdu_text_for_metrics(hypothesis).split()
        hypothesis_length += len(hypothesis_tokens)
        reference_length += len(reference_tokens)
        for order in range(1, maximum_order + 1):
            reference_grams = Counter(tuple(reference_tokens[i:i + order]) for i in range(len(reference_tokens) - order + 1))
            hypothesis_grams = Counter(tuple(hypothesis_tokens[i:i + order]) for i in range(len(hypothesis_tokens) - order + 1))
            matches[order - 1] += sum((reference_grams & hypothesis_grams).values())
            totals[order - 1] += sum(hypothesis_grams.values())
    if not hypothesis_length or not totals[0]:
        return None
    logs = []
    for order in range(maximum_order):
        numerator, denominator = (matches[order], totals[order]) if order == 0 else (matches[order] + 1, totals[order] + 1)
        if numerator == 0:
            return 0.0
        logs.append(math.log(numerator / denominator))
    brevity = 1.0 if hypothesis_length > reference_length else math.exp(1 - reference_length / hypothesis_length)
    return round(100 * brevity * math.exp(sum(logs) / maximum_order), 4)


def compute_rouge_l(references: list[str], hypotheses: list[str]) -> float | None:
    scores = []
    for reference, hypothesis in zip(references, hypotheses):
        first, second = normalise_urdu_text_for_metrics(reference).split(), normalise_urdu_text_for_metrics(hypothesis).split()
        if not first or not second:
            scores.append(0.0)
            continue
        table = np.zeros((len(first) + 1, len(second) + 1), dtype=np.int32)
        for i, token in enumerate(first, 1):
            for j, other in enumerate(second, 1):
                table[i, j] = table[i - 1, j - 1] + 1 if token == other else max(table[i - 1, j], table[i, j - 1])
        common = table[-1, -1]
        precision, recall = common / len(second), common / len(first)
        scores.append(2 * precision * recall / (precision + recall) if common else 0.0)
    return round(100 * float(np.mean(scores)), 4) if scores else None


def compute_urdu_text_metrics(references: list[str], hypotheses: list[str]) -> dict:
    """Hypothesis '' for rejected inputs (they count)."""
    exact = sum(normalise_urdu_text_for_metrics(r) == normalise_urdu_text_for_metrics(h) for r, h in zip(references, hypotheses))
    return {"exact_text_match": round(exact / len(references), 6) if references else None,
            "chrf": compute_character_f_score(references, hypotheses), "bleu": compute_bleu(references, hypotheses),
            "rouge_l": compute_rouge_l(references, hypotheses),
            "normalisation": "NFC + whitespace collapse; BLEU whitespace tokens; retrieval outputs, not generative translation"}
