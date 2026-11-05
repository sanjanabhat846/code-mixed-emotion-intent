"""Inter-Annotator Agreement (IAA) and Quality Measurement Calculator.

Implements rigorous multi-task agreement metrics:
1. Cohen's Kappa for single-label nominal intent classification.
2. Label-wise Cohen's Kappa, mean Jaccard agreement, and Hamming agreement for multi-label emotion.
3. Token-level accuracy and Cohen's Kappa for sequence language identification.
4. Per-class agreement and confusion analysis.
5. Automated disagreement detection for adjudication pipelines.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any, Dict, List, Optional, Set, Tuple


class AgreementCalculator:
    """Computes inter-annotator agreement across intent, emotion, and token LID."""

    EMOTION_CLASSES = [
        "JOY",
        "SADNESS",
        "ANGER",
        "FEAR",
        "STRESS_FRUSTRATION",
        "NEUTRAL",
    ]

    INTENT_CLASSES = [
        "SEEKING_HELP",
        "SEEKING_MOTIVATION",
        "VENTING",
        "ASKING_INFORMATION",
        "MAKING_REQUEST",
        "GRATITUDE",
        "UNRESOLVED_AMBIGUOUS",
    ]

    LID_TAGS = ["KN", "HI", "EN", "EMOJI", "OTHER"]

    # -------------------------------------------------------------------------
    # 1. Single-Label Intent Agreement (Cohen's Kappa)
    # -------------------------------------------------------------------------
    def calculate_cohens_kappa(
        self,
        labels_a: List[str],
        labels_b: List[str],
        classes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compute Cohen's Kappa for two annotators on nominal categories."""
        if len(labels_a) != len(labels_b):
            raise ValueError(
                f"Label lists must be of equal length: got {len(labels_a)} and {len(labels_b)}"
            )

        n = len(labels_a)
        if n == 0:
            return {"kappa": 0.0, "observed_agreement": 0.0, "expected_agreement": 0.0, "total_instances": 0}

        all_classes = sorted(list(classes or set(labels_a).union(set(labels_b))))

        # Observed agreement (Po)
        agreements = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
        po = agreements / n

        # Expected agreement by chance (Pe)
        counts_a = Counter(labels_a)
        counts_b = Counter(labels_b)
        pe = sum((counts_a[c] / n) * (counts_b[c] / n) for c in all_classes)

        # Kappa calculation
        if math.isclose(pe, 1.0):
            kappa = 1.0 if math.isclose(po, 1.0) else 0.0
        else:
            kappa = (po - pe) / (1.0 - pe)

        # Build confusion matrix
        confusion_matrix: Dict[str, Dict[str, int]] = {
            ca: {cb: 0 for cb in all_classes} for ca in all_classes
        }
        for a, b in zip(labels_a, labels_b):
            if a in confusion_matrix and b in confusion_matrix[a]:
                confusion_matrix[a][b] += 1

        # Per-class agreement statistics
        per_class_stats: Dict[str, Dict[str, float]] = {}
        for c in all_classes:
            tp = confusion_matrix[c][c]
            fn = sum(confusion_matrix[c][cb] for cb in all_classes if cb != c)
            fp = sum(confusion_matrix[ca][c] for ca in all_classes if ca != c)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            per_class_stats[c] = {
                "agreed_count": tp,
                "ann_a_count": counts_a[c],
                "ann_b_count": counts_b[c],
                "f1_agreement": round(f1, 4),
            }

        return {
            "kappa": round(kappa, 4),
            "observed_agreement": round(po, 4),
            "expected_agreement": round(pe, 4),
            "total_instances": n,
            "classes": all_classes,
            "confusion_matrix": confusion_matrix,
            "per_class_stats": per_class_stats,
        }

    # -------------------------------------------------------------------------
    # 2. Multi-Label Emotion Agreement
    # -------------------------------------------------------------------------
    def calculate_multilabel_emotion_agreement(
        self,
        emotion_sets_a: List[List[str]],
        emotion_sets_b: List[List[str]],
        classes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compute multi-label agreement using label-wise Kappa, Jaccard, and Hamming measures.

        Standard Fleiss' Kappa is not naively applied to multi-label set allocations because
        it assumes mutually exclusive nominal categories. We decompose into binary label-wise
        decisions and instance-level Jaccard similarity.
        """
        if len(emotion_sets_a) != len(emotion_sets_b):
            raise ValueError("Emotion set lists must be equal in length.")

        n = len(emotion_sets_a)
        if n == 0:
            return {"mean_jaccard": 0.0, "hamming_agreement": 0.0, "macro_kappa": 0.0, "total_instances": 0}

        target_classes = classes or self.EMOTION_CLASSES

        # 1. Instance-level Jaccard Agreement
        jaccard_scores: List[float] = []
        for set_a, set_b in zip(emotion_sets_a, emotion_sets_b):
            s_a = set(set_a)
            s_b = set(set_b)
            if not s_a and not s_b:
                jaccard_scores.append(1.0)
            else:
                inter = len(s_a.intersection(s_b))
                union = len(s_a.union(s_b))
                jaccard_scores.append(inter / union if union > 0 else 0.0)

        mean_jaccard = sum(jaccard_scores) / n

        # 2. Label-wise binary Cohen's Kappa & Hamming agreement
        label_kappas: Dict[str, float] = {}
        total_binary_decisions = n * len(target_classes)
        correct_binary_decisions = 0

        for c in target_classes:
            binary_a = ["1" if c in s else "0" for s in emotion_sets_a]
            binary_b = ["1" if c in s else "0" for s in emotion_sets_b]

            kappa_res = self.calculate_cohens_kappa(binary_a, binary_b, classes=["0", "1"])
            label_kappas[c] = kappa_res["kappa"]
            correct_binary_decisions += sum(1 for a, b in zip(binary_a, binary_b) if a == b)

        hamming_agreement = correct_binary_decisions / total_binary_decisions if total_binary_decisions > 0 else 0.0
        macro_kappa = sum(label_kappas.values()) / len(label_kappas) if label_kappas else 0.0

        return {
            "mean_jaccard_agreement": round(mean_jaccard, 4),
            "hamming_agreement": round(hamming_agreement, 4),
            "macro_kappa": round(macro_kappa, 4),
            "per_emotion_kappa": label_kappas,
            "total_instances": n,
        }

    # -------------------------------------------------------------------------
    # 3. Token-Level Language Identification Agreement
    # -------------------------------------------------------------------------
    def calculate_token_lid_agreement(
        self,
        token_tags_a: List[List[Dict[str, Any]]],
        token_tags_b: List[List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """Compute token-level alignment accuracy and Cohen's Kappa for sequence LID tags."""
        flat_tags_a: List[str] = []
        flat_tags_b: List[str] = []
        mismatched_sequence_count = 0

        for seq_a, seq_b in zip(token_tags_a, token_tags_b):
            # Check length alignment
            if len(seq_a) != len(seq_b):
                mismatched_sequence_count += 1
                min_len = min(len(seq_a), len(seq_b))
                seq_a = seq_a[:min_len]
                seq_b = seq_b[:min_len]

            for t_a, t_b in zip(seq_a, seq_b):
                flat_tags_a.append(t_a.get("tag", "OTHER").upper())
                flat_tags_b.append(t_b.get("tag", "OTHER").upper())

        total_tokens = len(flat_tags_a)
        if total_tokens == 0:
            return {"token_accuracy": 0.0, "token_kappa": 0.0, "total_tokens": 0}

        token_kappa_res = self.calculate_cohens_kappa(flat_tags_a, flat_tags_b, classes=self.LID_TAGS)

        return {
            "token_accuracy": token_kappa_res["observed_agreement"],
            "token_kappa": token_kappa_res["kappa"],
            "total_tokens": total_tokens,
            "mismatched_sequences": mismatched_sequence_count,
            "tag_confusion": token_kappa_res["confusion_matrix"],
            "per_tag_stats": token_kappa_res["per_class_stats"],
        }

    # -------------------------------------------------------------------------
    # 4. Multi-Task Batch Evaluation & Disagreement Flagging
    # -------------------------------------------------------------------------
    def evaluate_batch_agreement(
        self,
        tasks_a: Dict[str, Dict[str, Any]],
        tasks_b: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Evaluate agreement across all overlapping records and extract items for adjudication."""
        overlapping_ids = sorted(list(set(tasks_a.keys()).intersection(set(tasks_b.keys()))))
        if not overlapping_ids:
            return {"status": "NO_OVERLAPPING_RECORDS", "overlap_count": 0}

        intent_a = [tasks_a[mid]["intent_label"] for mid in overlapping_ids]
        intent_b = [tasks_b[mid]["intent_label"] for mid in overlapping_ids]

        emotion_a = [tasks_a[mid]["emotion_labels"] for mid in overlapping_ids]
        emotion_b = [tasks_b[mid]["emotion_labels"] for mid in overlapping_ids]

        token_a = [tasks_a[mid].get("token_language_tags", []) for mid in overlapping_ids]
        token_b = [tasks_b[mid].get("token_language_tags", []) for mid in overlapping_ids]

        intent_agreement = self.calculate_cohens_kappa(intent_a, intent_b, classes=self.INTENT_CLASSES)
        emotion_agreement = self.calculate_multilabel_emotion_agreement(emotion_a, emotion_b, classes=self.EMOTION_CLASSES)
        token_agreement = self.calculate_token_lid_agreement(token_a, token_b)

        # Flag records requiring adjudication
        adjudication_queue: List[Dict[str, Any]] = []
        for mid in overlapping_ids:
            ta = tasks_a[mid]
            tb = tasks_b[mid]

            intent_diff = ta["intent_label"] != tb["intent_label"]
            emotion_diff = set(ta["emotion_labels"]) != set(tb["emotion_labels"])

            if intent_diff or emotion_diff:
                adjudication_queue.append({
                    "message_id": mid,
                    "original_text": ta.get("original_text", ""),
                    "intent_a": ta["intent_label"],
                    "intent_b": tb["intent_label"],
                    "emotion_a": ta["emotion_labels"],
                    "emotion_b": tb["emotion_labels"],
                    "disagreement_types": [
                        t for t, cond in [("INTENT", intent_diff), ("EMOTION", emotion_diff)] if cond
                    ],
                })

        return {
            "total_overlapping_records": len(overlapping_ids),
            "disagreements_count": len(adjudication_queue),
            "adjudication_rate": round(len(adjudication_queue) / len(overlapping_ids), 4),
            "intent_agreement": intent_agreement,
            "emotion_agreement": emotion_agreement,
            "token_agreement": token_agreement,
            "adjudication_queue": adjudication_queue,
        }
