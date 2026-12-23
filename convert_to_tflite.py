from pathlib import Path

import tensorflow as tf


SOURCE = Path(__file__).resolve().parents[1] / (
    "Arry1_model1_TraningData1_I_II_aVR_AFIB_5s.h5"
)
OUTPUT = Path(__file__).resolve().parent / "model" / "ecg_model.tflite"


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"No existe el modelo: {SOURCE}")

    model = tf.keras.models.load_model(SOURCE, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = []
    tflite_model = converter.convert()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(tflite_model)
    print(f"Modelo TFLite generado: {OUTPUT}")
    print(f"Tamano: {len(tflite_model) / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
