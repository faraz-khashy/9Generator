import tensorflow as tf
from tensorflow.keras import layers, Model

class Encoder(Model):
    def __init__(self):
        super().__init__()
        self.conv1 = layers.Conv2D(filters=32, kernel_size=(3,3), padding='same')
        self.conv2 = layers.Conv2D(filters=64, kernel_size=(3,3), padding='same')
        self.conv3 = layers.Conv2D(filters=128, kernel_size=(5,5), padding='same')
        self.bn1 = layers.BatchNormalization()
        self.bn2 = layers.BatchNormalization()
        self.bn3 = layers.BatchNormalization()
        self.relu = layers.ReLU()
        self.dropout = layers.Dropout(rate=0.1)
        self.max_pool = layers.MaxPooling2D(pool_size=(2,2))
        self.flatten = layers.Flatten()
        self.dense = layers.Dense(128)

    def call(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.max_pool(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.max_pool(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.max_pool(x)

        x = self.flatten(x)
        x = self.dense(x)
        return x

class Decoder(Model):
    def __init__(self):
        super().__init__()
        self.ln1 = layers.Dense(1000)
        self.ln2 = layers.Dense(800)
        self.ln3 = layers.Dense(784)
        self.relu = layers.ReLU()
        self.sigmoid = layers.Activation('sigmoid')
        self.reshape = layers.Reshape((28,28,1))

    def call(self, x):
        x = self.ln1(x)
        x = self.relu(x)
        x = self.ln2(x)
        x = self.relu(x)  # Added activation
        x = self.ln3(x)
        x = self.sigmoid(x)
        x = self.reshape(x)
        return x

class PatternRecognizer(Model):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.mha = layers.MultiHeadAttention(
            num_heads = 4,
            key_dim = 32,
            dropout = 0.1
            )
        self.flatten = layers.Flatten()

    def call(self,p0,p1,p2,p3,p4,p5,p6,p7,p8):
        p0 = self.encoder(p0)
        p1 = self.encoder(p1)
        p2 = self.encoder(p2)
        p3 = self.encoder(p3)
        p4 = self.encoder(p4)
        p5 = self.encoder(p5)
        p6 = self.encoder(p6)
        p7 = self.encoder(p7)
        p8 = self.encoder(p8)

        x = tf.stack([p0,p1,p2,p3,p4,p5,p6,p7,p8], axis=1)
        attended_output = self.mha(x,x,x)
        attended_output = self.flatten(attended_output)

        reconstructed = self.decoder(attended_output)
        return reconstructed
