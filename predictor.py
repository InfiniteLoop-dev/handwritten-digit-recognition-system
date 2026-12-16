"""Load a CNN or MLP and convert predictions to Python values."""
from math import isclose, isfinite
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("cnn_model.keras")
MLP_PATH = MODEL_PATH.with_name("mlp_model.keras")


def format_prediction(scores):
    try:
        probabilities = [float(value) for value in scores]
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("模型返回了无法转换的概率值。") from error
    if len(probabilities) != 10 or not all(
        isfinite(p) and 0 <= p <= 1 for p in probabilities
    ):
        raise ValueError("模型应返回 0 到 9 共十个有效概率。")
    if not isclose(sum(probabilities), 1.0, abs_tol=1e-5):
        raise ValueError("概率总和应为 1，请确认模型输出已使用 softmax。")
    digit = max(range(10), key=probabilities.__getitem__)
    return {"digit": digit, "probabilities": probabilities}


class DigitPredictor:
    def __init__(self, model, preprocess):
        self.model = model
        self.preprocess = preprocess

    @classmethod
    def load(cls, path=MODEL_PATH):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"请将训练好的模型放到 {path}")
        from tensorflow.keras.models import load_model
        from preprocessing import preprocess_image

        try:
            # Keras loading API (inference only):
            # https://keras.io/api/models/model_saving_apis/model_saving_and_loading/
            model = load_model(path, compile=False)
        except Exception as error:
            raise ValueError(f"无法加载模型 {path}，请检查文件及训练环境版本。原因：{error}") from error
        if model.input_shape != (None, 28, 28, 1) or model.output_shape != (None, 10):
            raise ValueError(f"模型输入或输出形状不符合约定：{model.input_shape} → {model.output_shape}")
        return cls(model, preprocess_image)

    def predict(self, image):
        if image is None:
            raise ValueError("请先手写数字或上传图片。")
        try:
            batch = self.preprocess(image)
        except OSError as error:
            raise ValueError("图片读取失败，请重新上传清晰、完整的图片。") from error
        if (getattr(batch, "shape", None) != (1, 28, 28, 1)
                or str(getattr(batch, "dtype", None)) != "float32"):
            raise ValueError("预处理应返回形状为 (1, 28, 28, 1) 的 float32 数组。")
        minimum, maximum = batch.min(), batch.max()
        if not 0 <= minimum <= maximum <= 1:
            raise ValueError("像素值应在 0 到 1 之间。")
        if maximum == minimum:
            raise ValueError("图片为空白，请重新输入。")
        try:
            output = self.model.predict(batch, verbose=0)
        except Exception as error:
            raise ValueError(f"模型预测失败，请检查模型与输入格式。原因：{error}") from error
        if getattr(output, "shape", None) != (1, 10):
            raise ValueError("模型输出形状应为 (1, 10)。")
        return format_prediction(output[0])


def demo_predict(image):
    """Fixed scores for UI integration only."""
    if image is None:
        raise ValueError("请先手写数字或上传图片。")
    return format_prediction([0.01] * 7 + [0.90, 0.02, 0.01])
