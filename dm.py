import numpy as np
import tensorflow as tf

tf.keras.utils.set_random_seed(42)

# Si solo ejecutas esta parte (sin Parte A), definimos corpus y helpers aquí.
try:
    SEQ
except NameError:
    CORPUS = r'''
def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)

def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

class Punto:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def distancia_origen(self):
        return (self.x ** 2 + self.y ** 2) ** 0.5

for i in range(10):
    print(i, fibonacci(i))

def suma_lista(valores):
    total = 0
    for valor in valores:
        total += valor
    return total


def es_par(numero):
    return numero % 2 == 0


def contar_vocales(texto):
    vocales = "aeiouAEIOU"
    contador = 0
    for caracter in texto:
        if caracter in vocales:
            contador += 1
    return contador


class Rectangulo:
    def __init__(self, ancho, alto):
        self.ancho = ancho
        self.alto = alto

    def area(self):
        return self.ancho * self.alto

    def perimetro(self):
        return 2 * (self.ancho + self.alto)


datos = [3, 5, 8, 13, 21]
print("Suma:", suma_lista(datos))
print("Par:", es_par(8))
print("Vocales:", contar_vocales("Inteligencia Artificial"))
rect = Rectangulo(4, 7)
print("Area:", rect.area())
print("Perimetro:", rect.perimetro())
'''
    chars = sorted(set(CORPUS))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    VOCAB_SIZE = len(chars)

    def encode(s):
        return [stoi[c] for c in s]

    def decode(ids):
        return "".join(itos[i] for i in ids)

    SEQ = np.array(encode(CORPUS), dtype=np.int64)

block_size_tf = 32
X_rows_tf, Y_rows_tf = [], []
for i in range(0, len(SEQ) - block_size_tf):
    X_rows_tf.append(SEQ[i : i + block_size_tf])
    Y_rows_tf.append(SEQ[i + 1 : i + 1 + block_size_tf])

X_tf = np.stack(X_rows_tf)
Y_tf = np.stack(Y_rows_tf)

embed_dim_tf = 48
hidden_tf = 64

model_tf = tf.keras.Sequential(
    [
        tf.keras.layers.Input(shape=(block_size_tf,)),
        tf.keras.layers.Embedding(VOCAB_SIZE, embed_dim_tf),
        tf.keras.layers.SimpleRNN(hidden_tf, activation="tanh", return_sequences=True),
        tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(VOCAB_SIZE)),
    ]
)

model_tf.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
)

model_tf.summary()

history = model_tf.fit(
    X_tf,
    Y_tf,
    epochs=120,
    batch_size=16,
    verbose=0,
)
print("épocas:", len(history.history["loss"]))
print("pérdida inicial:", float(history.history["loss"][0]))
print("pérdida final:", float(history.history["loss"][-1]))