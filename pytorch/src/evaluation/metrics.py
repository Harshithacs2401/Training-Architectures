import torch


def accuracy(
    predictions,
    targets,
):
    correct = (
        predictions == targets
    ).sum().item()

    total = targets.numel()

    return correct / total


def precision(
    predictions,
    targets,
    num_classes,
):
    precisions = []

    for class_id in range(num_classes):

        true_positive = (
            (predictions == class_id)
            & (targets == class_id)
        ).sum().item()

        false_positive = (
            (predictions == class_id)
            & (targets != class_id)
        ).sum().item()

        denominator = (
            true_positive + false_positive
        )

        if denominator == 0:
            class_precision = 0.0
        else:
            class_precision = (
                true_positive / denominator
            )

        precisions.append(
            class_precision
        )

    return sum(precisions) / len(precisions)


def recall(
    predictions,
    targets,
    num_classes,
):
    recalls = []

    for class_id in range(num_classes):

        true_positive = (
            (predictions == class_id)
            & (targets == class_id)
        ).sum().item()

        false_negative = (
            (predictions != class_id)
            & (targets == class_id)
        ).sum().item()

        denominator = (
            true_positive + false_negative
        )

        if denominator == 0:
            class_recall = 0.0
        else:
            class_recall = (
                true_positive / denominator
            )

        recalls.append(
            class_recall
        )

    return sum(recalls) / len(recalls)


def f1_score(
    precision_value,
    recall_value,
):
    denominator = (
        precision_value + recall_value
    )

    if denominator == 0:
        return 0.0

    return (
        2
        * precision_value
        * recall_value
        / denominator
    )


def confusion_matrix(
    predictions,
    targets,
    num_classes,
):
    matrix = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.int64,
    )

    for target, prediction in zip(
        targets,
        predictions,
    ):
        matrix[
            target,
            prediction,
        ] += 1

    return matrix
