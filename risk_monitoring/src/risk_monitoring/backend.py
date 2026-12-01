import numpy as np


def array_module(device: str):
    """NumPy for 'cpu', CuPy for 'gpu'."""
    if device == "cpu":
        return np
    if device == "gpu":
        try:
            import cupy
        except ImportError as error:
            raise RuntimeError("Device 'gpu' needs CuPy in the image and the container started with --gpus all.") \
                from error
        return cupy
    raise ValueError(f"Unknown device '{device}', use 'cpu' or 'gpu'.")


def to_numpy(array) -> np.ndarray:
    """Copies a CuPy array to the host; returns NumPy arrays as they are."""
    return array.get() if hasattr(array, "get") else np.asarray(array)
