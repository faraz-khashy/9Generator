import tensorflow as tf
from tensorflow.keras import layers,Model
from tensorflow import keras

class Digit9Generator(Model):
    def __init__(self):
        super().__init__()

        self.encoder = keras.Sequential([
            layers.Conv2D(32,(3,3),activation='relu',padding='same'),
            layers.MaxPooling2D((2,2)),
            layers.Conv2D(64,(3,3),activation='relu',padding='same'),
            layers.MaxPooling2D((2,2)),
            layers.Conv2D(128,(3,3),activation='relu',padding='same'),
            layers.GlobalAveragePooling2D()
            ])

        self.attention = layers.MultiHeadAttention(
            num_heads = 4,
            key_dim = 32,
            dropout = 0.1
            )

        self.flatten = layers.Flatten()

        self.decoder = keras.Sequential([
            layers.Dense(800,activation='relu'),
            layers.Dropout(0.1),
            layers.Dense(512,activation='relu'),
            layers.Dense(7*7*64,activation='relu'),
            layers.Reshape((7,7,64)),
            layers.Conv2DTranspose(64,(3,3),strides=2,activation='relu',padding='same'),
            layers.Conv2DTranspose(32,(3,3),strides=2,activation='relu',padding='same'),
            layers.Conv2D(1,(3,3),activation='sigmoid',padding='same')
            ])

    def call(self,images,training=False):

        encoded_features = [
            self.encoder(images[:,i],training=training)
            for i in range(9)
            ]

        x = tf.stack(encoded_features,axis=1)
        attended = self.attention(x,x,x,training=training)
        flattened = self.flatten(attended)

        output_image = self.decoder(flattened,training=training)
        return output_image
