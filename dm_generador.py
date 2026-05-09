import argparse
import os

import numpy as np
import tensorflow as tf


tf.keras.utils.set_random_seed(42)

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
SEQ = np.array([stoi[c] for c in CORPUS], dtype=np.int64)

MODEL_PATH = "char_rnn_model.keras"
META_PATH = "char_rnn_meta.npz"

BLOCK_SIZE = 32
EMBED_DIM = 48
HIDDEN_DIM = 64


def build_training_data(seq, block_size):
    x_rows, y_rows = [], []
    for i in range(0, len(seq) - block_size):
        x_rows.append(seq[i : i + block_size])
        y_rows.append(seq[i + 1 : i + 1 + block_size])
    return np.stack(x_rows), np.stack(y_rows)


def build_model(vocab_size, block_size, embed_dim, hidden_dim):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(block_size,)),
            tf.keras.layers.Embedding(vocab_size, embed_dim),
            tf.keras.layers.SimpleRNN(hidden_dim, activation="tanh", return_sequences=True),
            tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(vocab_size)),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    return model


def save_artifacts(model, chars_local, block_size, embed_dim, hidden_dim):
    model.save(MODEL_PATH)
    np.savez(
        META_PATH,
        chars=np.array(chars_local),
        block_size=np.array([block_size], dtype=np.int64),
        embed_dim=np.array([embed_dim], dtype=np.int64),
        hidden_dim=np.array([hidden_dim], dtype=np.int64),
    )


def load_artifacts():
    meta = np.load(META_PATH, allow_pickle=True)
    chars_local = list(meta["chars"])
    block_size_local = int(meta["block_size"][0])
    embed_dim_local = int(meta["embed_dim"][0])
    hidden_dim_local = int(meta["hidden_dim"][0])
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return model, chars_local, block_size_local, embed_dim_local, hidden_dim_local


def sample_next_id(last_logits, temperature):
    temperature = max(1e-6, float(temperature))
    scaled_logits = last_logits / temperature
    next_id = tf.random.categorical(scaled_logits[None, :], num_samples=1)
    return int(next_id.numpy()[0, 0])


def generate_text(model, prompt, stoi_map, itos_map, block_size, max_new_tokens=200, temperature=0.8):
    if not prompt:
        prompt = "def "

    pad_id = stoi_map.get(" ", 0)
    ids = [stoi_map[c] for c in prompt if c in stoi_map]
    if not ids:
        ids = [pad_id]

    for _ in range(max_new_tokens):
        x = ids[-block_size:]
        if len(x) < block_size:
            x = [pad_id] * (block_size - len(x)) + x
        x_in = np.array([x], dtype=np.int64)
        logits = model.predict(x_in, verbose=0)[0, -1, :]
        ids.append(sample_next_id(logits, temperature))

    return "".join(itos_map[i] for i in ids)


def main():
    parser = argparse.ArgumentParser(
        description="Char RNN: train, save/load, and generate text."
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Force training even if a saved model exists.",
    )
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs.")
    parser.add_argument("--prompt", type=str, default="def ", help="Initial prompt.")
    parser.add_argument("--tokens", type=int, default=180, help="Characters to generate.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature.")
    args = parser.parse_args()

    use_saved_model = (
        os.path.exists(MODEL_PATH)
        and os.path.exists(META_PATH)
        and not args.train
    )

    if use_saved_model:
        model, loaded_chars, block_size, _, _ = load_artifacts()
        local_stoi = {ch: i for i, ch in enumerate(loaded_chars)}
        local_itos = {i: ch for ch, i in local_stoi.items()}
        print("Loaded model from disk. No retraining required.")
    else:
        x_train, y_train = build_training_data(SEQ, BLOCK_SIZE)
        model = build_model(VOCAB_SIZE, BLOCK_SIZE, EMBED_DIM, HIDDEN_DIM)
        model.summary()

        history = model.fit(
            x_train,
            y_train,
            epochs=args.epochs,
            batch_size=16,
            verbose=0,
        )
        print("epochs:", len(history.history["loss"]))
        print("initial_loss:", float(history.history["loss"][0]))
        print("final_loss:", float(history.history["loss"][-1]))

        save_artifacts(model, chars, BLOCK_SIZE, EMBED_DIM, HIDDEN_DIM)
        print(f"Model saved at: {MODEL_PATH}")
        print(f"Metadata saved at: {META_PATH}")

        local_stoi = stoi
        local_itos = itos
        block_size = BLOCK_SIZE

    text_out = generate_text(
        model,
        prompt=args.prompt,
        stoi_map=local_stoi,
        itos_map=local_itos,
        block_size=block_size,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
    )

    print("\n=== GENERATED TEXT ===")
    print(text_out)


if __name__ == "__main__":
    main()
