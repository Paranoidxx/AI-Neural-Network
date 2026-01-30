import tensorflow as tf


def build_model(input_shape=(28 * 28,)) -> tf.keras.Model:
    """
    Build a simple dense neural network for MNIST classification.

    Args:
        input_shape: Shape of the flattened input images.

    Returns:
        A compiled tf.keras.Model ready for training.
    """
    model = tf.keras.Sequential(
        [
            tf.keras.layers.InputLayer(input_shape=input_shape),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


__all__ = ["build_model"]
