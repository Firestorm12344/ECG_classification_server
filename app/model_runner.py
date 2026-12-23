import os
import threading
from pathlib import Path

import numpy as np

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter


CLASS_NAMES = ("SR", "AFIB", "ST", "SB")
SAMPLE_COUNT = 2500


class ECGModelRunner:
    def __init__(self, model_path: str | None = None) -> None:
        default_path = Path(__file__).resolve().parents[1] / "model" / "ecg_model.tflite"
        path = Path(model_path or os.getenv("ECG_MODEL_PATH", str(default_path)))
        if not path.is_file():
            raise FileNotFoundError(f"No existe el modelo TFLite: {path}")

        threads = max(1, int(os.getenv("TFLITE_THREADS", "1")))
        self.interpreter = Interpreter(model_path=str(path), num_threads=threads)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self._lock = threading.Lock()

        if len(self.input_details) != 3:
            raise ValueError(
                f"Se esperan 3 entradas (I, II, aVR), se encontraron "
                f"{len(self.input_details)}."
            )

    def predict(self, i: np.ndarray, ii: np.ndarray, avr: np.ndarray) -> dict:
        arrays = []
        for name, values in (("I", i), ("II", ii), ("aVR", avr)):
            array = np.asarray(values, dtype=np.float32)
            if array.shape != (SAMPLE_COUNT,):
                raise ValueError(
                    f"La derivacion {name} debe tener {SAMPLE_COUNT} puntos."
                )
            arrays.append(array.reshape(1, SAMPLE_COUNT, 1))

        with self._lock:
            for detail, array in zip(self.input_details, arrays):
                self.interpreter.set_tensor(detail["index"], array)
            self.interpreter.invoke()
            probabilities = np.asarray(
                self.interpreter.get_tensor(self.output_details[0]["index"]),
                dtype=np.float32,
            )[0]

        probabilities = np.maximum(probabilities, 0.0)
        total = float(probabilities.sum())
        if total > 0:
            probabilities = probabilities / total

        class_index = int(np.argmax(probabilities))
        return {
            "class_index": class_index,
            "class_name": CLASS_NAMES[class_index],
            "probabilities": {
                name: float(probability)
                for name, probability in zip(CLASS_NAMES, probabilities)
            },
        }
