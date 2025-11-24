import tensorflow as tf
import numpy as np

class TFEmbedder(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.d1 = tf.keras.layers.Dense(128, activation="relu")
        self.d2 = tf.keras.layers.Dense(64, activation="relu")
    
    def call(self,x):
        return self.d2(self.d1(x))

    
def tf_embed(text: str):
    tokens = np.array([len(text), sum(ord(c) for c in text)])
    tokens = tokens.reshape(1, -1)
    model = TFEmbedder()
    emb = model(tokens)
    return emb.numpy()[0]