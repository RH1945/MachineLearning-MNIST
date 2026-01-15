# Clasificación de digitos en red neuronal, MNIST dataset.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Lista de digitos MNIST
data = pd.read_csv("digit-recognizer/train.csv")

# Forma de la matrix (mezclando la muestra)
data = np.array(data)
m, n = data.shape
np.random.shuffle(data)

data_dev = data[0:1000].T
X_dev = data_dev[1:n]
Y_dev = data_dev[0]
X_dev = X_dev / 255.0

data_train = data[1000:m].T
X_train = data_train[1:n]
X_train = X_train / 255.0
Y_train = data_train[0]
m_train: int
_, m_train = X_train.shape


# Pesos a los nodos
def init_params():
    W1 = np.random.rand(10, 784) - 0.5
    b1 = np.random.rand(10, 1) - 0.5
    W2 = np.random.rand(10, 10) - 0.5
    b2 = np.random.rand(10, 1) - 0.5
    return W1, b1, W2, b2


# Funcion de activación Rectified Linear deriv_ReLU()deriv_ReLU()(Z):
def ReLU(Z):
    return np.maximum(Z, 0)


# Funcion de activacion para la capa de output (transforma los resultados a un un digito entre 0 y 1)
def softmax(Z):
    A = np.exp(Z) / sum(np.exp(Z))
    return A


# Propagacion, con pesos
def forward_propagation(X, W1, b1, W2, b2):
    Z1 = W1.dot(X) + b1
    A1 = deriv_ReLU(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2


# Derivativo de ReLU()
def deriv_ReLU(Z):
    return Z > 0


# El error
def one_hot(Y):
    one_hot_Y = np.zeros((Y.size, Y.max() + 1))
    one_hot_Y[np.arange(Y.size), Y] = 1
    one_hot_Y = one_hot_Y.T
    return one_hot_Y


# Desde la prediccion, vemos como contribuyo la propagacion previa y ajustamos el error.
def back_propagation(Z1, A1, Z2, A2, W1, W2, X, Y, ):
    m = Y.size
    one_hot_Y = one_hot(Y)
    dZ2 = A2 - one_hot_Y  # Tomamos el primer error, con los pesos y ajustamos el error
    dW2 = 1 / m * dZ2.dot(A1.T)
    db2 = 1 / m * np.sum(dZ2)  # la media de el error absoluto.
    dZ1 = W2.T.dot(dZ2) * deriv_ReLU(Z1)
    dW1 = 1 / m * dZ1.dot(X.T)
    db1 = 1 / m * np.sum(dZ1)
    return dW1, db1, dW2, db2


# alpha = learning rate
# Actualizamos los resultados a partir de back prop.
def update_params(W1, b1, W2, b2, dW1, dW2, db1, db2, alpha):
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    return W1, b1, W2, b2


# Aqui conseguimos la prediccion del error
def get_predictions(A2):
    return np.argmax(A2, 0)


def get_accuarcy(predictions, Y):
    print(predictions, Y)
    return np.sum(predictions == Y) / Y.size


def gradient_descent(X, Y, alpha, iterations):
    W1, b1, W2, b2 = init_params()
    for i in range(iterations):
        Z1, A1, Z2, A2 = forward_propagation(X, W1, b1, W2, b2)
        dW1, db1, dW2, db2 = back_propagation(Z1=Z1, A1=A1, Z2=Z2, A2=A2, W1=W1, W2=W2, X=X, Y=Y)
        W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, dW2, db1, db2, alpha)
        if i % 10 == 0:
            print("Iteration: ", i)
            predictions = get_predictions(A2)
            print(get_accuarcy(predictions, Y))
    return W1, b1, W2, b2


# alpha = learning rate
W1, b1, W2, b2 = gradient_descent(X_train, Y_train, 0.10, 500)


def make_predictions(X, W1, b1, W2, b2):
    _, _, _, A2 = forward_propagation(X, W1, b1, W2, b2)
    predictions = get_predictions(A2)
    return predictions


def test_prediction(index, W1, b1, W2, b2):
    current_image = X_train[:, index, None]
    prediction = make_predictions(X_train[:, index, None], W1, b1, W2, b2)
    label = Y_train[index]
    print("Prediction: ", prediction)
    print("Label: ", label)

    current_image = current_image.reshape((28, 28)) * 255
    plt.gray()
    plt.imshow(current_image, interpolation='nearest')
    plt.show()


test_prediction(0, W1, b1, W2, b2)
test_prediction(1, W1, b1, W2, b2)
test_prediction(2, W1, b1, W2, b2)
test_prediction(3, W1, b1, W2, b2)

dev_predictions = make_predictions(X_dev, W1, b1, W2, b2)
get_accuarcy(dev_predictions, Y_dev)

#Tamaño de red = 2
#  Capa zero de 784 entradas
#  Capa uno –capa escondida– de 10 entradas
#  Capa tres –capa de resultados– de 10 entradas
