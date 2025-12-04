import random
import numpy as np
import matplotlib.pyplot as plt

def ler_imagens_ubyte(caminho):
    with open(caminho, 'rb') as f:
        data = f.read()

    # Pegando cabeçalho: 16 bytes
    magic = int.from_bytes(data[0:4], 'big')
    num_imgs = int.from_bytes(data[4:8], 'big')
    rows = int.from_bytes(data[8:12], 'big')
    cols = int.from_bytes(data[12:16], 'big')


    # Cada pixel é 1 byte => imagens começam no byte 16
    imagens = np.frombuffer(data, dtype=np.uint8, offset=16)
    imagens = imagens.reshape(num_imgs, rows, cols)

    return imagens

def ler_labels_ubyte(caminho):
    with open(caminho, 'rb') as f:
        data = f.read()

    magic = int.from_bytes(data[0:4], 'big')
    num_labels = int.from_bytes(data[4:8], 'big')

    labels = np.frombuffer(data, dtype=np.uint8, offset=8)

    return labels


def vectorized_result(j):
    """Return a 10-dimensional unit vector with a 1.0 in the jth position."""
    e = np.zeros((10, 1), dtype=np.float32)
    e[j] = 1.0
    return e


def load_data_wrapper():
    """Load MNIST data from the ubyte files in the `mnist/` directory and
    return (training_data, validation_data, test_data) in the same format
    used by the book's `mnist_loader.load_data_wrapper()`.

    - training_data: list of 2-tuples (x, y) where x is a (784,1) ndarray of
      floats in [0,1] and y is a (10,1) unit vector.
    - validation_data / test_data: lists of 2-tuples (x, y) where x is a
      (784,1) ndarray and y is the integer label.
    """
    # Read raw images and labels
    train_images = ler_imagens_ubyte("mnist/train-images-idx3-ubyte")
    train_labels = ler_labels_ubyte("mnist/train-labels-idx1-ubyte")
    test_images = ler_imagens_ubyte("mnist/t10k-images-idx3-ubyte")
    test_labels = ler_labels_ubyte("mnist/t10k-labels-idx1-ubyte")

    # Normalize and reshape to (num, 784)
    train_images = train_images.reshape(train_images.shape[0], 784).astype(np.float32) / 255.0
    test_images = test_images.reshape(test_images.shape[0], 784).astype(np.float32) / 255.0

    # Split training into training (50k) and validation (10k) to match mnist_loader
    if train_images.shape[0] >= 60000:
        tr_imgs = train_images[:50000]
        tr_lbls = train_labels[:50000]
        va_imgs = train_images[50000:60000]
        va_lbls = train_labels[50000:60000]
    else:
        # Fallback: if different number, use an 5:1 split
        split = int(train_images.shape[0] * 5 / 6)
        tr_imgs = train_images[:split]
        tr_lbls = train_labels[:split]
        va_imgs = train_images[split:]
        va_lbls = train_labels[split:]

    training_inputs = [np.reshape(x, (784, 1)) for x in tr_imgs]
    training_results = [vectorized_result(int(y)) for y in tr_lbls]
    training_data = list(zip(training_inputs, training_results))

    validation_inputs = [np.reshape(x, (784, 1)) for x in va_imgs]
    validation_data = list(zip(validation_inputs, [int(y) for y in va_lbls]))

    test_inputs = [np.reshape(x, (784, 1)) for x in test_images]
    test_data = list(zip(test_inputs, [int(y) for y in test_labels]))

    return (training_data, validation_data, test_data)




# Exibir a primeira imagem

if __name__ == "__main__":
    # Exemplo: onde seus arquivos estiverem
    imagens = ler_imagens_ubyte("mnist/train-images-idx3-ubyte")
    labels  = ler_labels_ubyte("mnist/train-labels-idx1-ubyte")
    n = random.randint(0, len(imagens))
    plt.imshow(imagens[n], cmap="gray")
    plt.title(f"Label: {labels[n]}")
    plt.show()
