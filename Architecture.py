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
        self.dropout = layers.Dropout(rate=0.2)
        self.max_pool = layers.MaxPooling2D(pool_size=(2,2))
        self.flatten = layers.Flatten()
        self.dense = layers.Dense(10)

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
        self.ln1 = layers.Dense(128)
        self.ln2 = layers.Dense(256)
        self.ln3 = layers.Dense(28*28)
        self.relu = layers.ReLU()  # Added ReLU for non-linearity
        self.sigmoid = layers.Activation('sigmoid')
        self.reshape = layers.Reshape((28,28,1))

    def call(self, x):
        x = self.ln1(x)
        x = self.relu(x)  # Added activation
        x = self.ln2(x)
        x = self.relu(x)  # Added activation
        x = self.ln3(x)
        x = self.sigmoid(x)
        x = self.reshape(x)
        return x

class PatternRecognizer(Model):
    def __init__(self):
        super().__init__()
        self.e0 = Encoder()
        self.e1 = Encoder()
        self.e2 = Encoder()
        self.e3 = Encoder()
        self.e4 = Encoder()
        self.e5 = Encoder()
        self.e6 = Encoder()
        self.e7 = Encoder()
        self.e8 = Encoder()
        self.d9 = Decoder()

    def call(self,p0,p1,p2,p3,p4,p5,p6,p7,p8):

        # Pass through encoders
        p0 = self.e0(p0)
        p1 = self.e1(p1)
        p2 = self.e2(p2)
        p3 = self.e3(p3)
        p4 = self.e4(p4)
        p5 = self.e5(p5)
        p6 = self.e6(p6)
        p7 = self.e7(p7)
        p8 = self.e8(p8)

        # Concatenate along the batch dimension (axis=0)
        x = tf.concat([p0,p1, p2, p3, p4, p5, p6, p7, p8], axis=-1)

        # Pass through decoder
        reconstructed = self.d9(x)

        return reconstructed
