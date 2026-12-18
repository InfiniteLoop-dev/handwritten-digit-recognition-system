"""Model definitions for handwritten digit recognition on MNIST."""

import tensorflow as tf


# CNN reference: F. Chollet, Simple MNIST convnet.
# https://keras.io/examples/vision/mnist_convnet/
def build_cnn(filters):
    # Only the first convolution varies between candidates.
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(filters, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )


# Dense baseline reference: TensorFlow 2 quickstart for beginners.
# https://www.tensorflow.org/tutorials/quickstart/beginner
def build_mlp():
    # Flatten the image into 784 pixel values.
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
