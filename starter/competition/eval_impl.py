"""架空の単一ラベル分類の例。コンペの評価指標に合わせて差し替える。"""


class Accuracy:
    name = "accuracy"
    higher_is_better = True

    def __call__(self, predictions, truth):
        if not truth or predictions.keys() != truth.keys():
            raise ValueError("expected matching nonempty ID sets")
        if any(len(row) != 1 or not row[0] for row in predictions.values()):
            raise ValueError("expected one nonempty prediction per ID")
        correct = sum(predictions[key][0] == label for key, label in truth.items())
        return {self.name: correct / len(truth)}


METRIC = Accuracy()
