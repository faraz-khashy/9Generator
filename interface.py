import numpy as np
import Architecture
import tensorflow as tf
import os
import cv2
import matplotlib.pyplot as plt

train_data = {i:np.load(f"data//train_{i}.npy") for i in range(10)}
test_data = {i:np.load(f"data//test_{i}.npy") for i in range(10)}
val_data = {i:np.load(f"data//val_{i}.npy") for i in range(10)}

model = Architecture2.PatternRecognizer()
if os.path.exists("2-weights.weights.h5"):
    dummy = [tf.zeros((1,28,28,1),dtype=tf.float32) for _ in range(9)]
    _ = model(*dummy)
    model.load_weights("2-weights.weights.h5")
    print("Weights loaded")

predict = model(
    test_data[0][4].reshape(1,28,28,1),
    test_data[1][4].reshape(1,28,28,1),
    test_data[2][4].reshape(1,28,28,1),
    test_data[3][4].reshape(1,28,28,1),
    test_data[4][4].reshape(1,28,28,1),
    test_data[5][4].reshape(1,28,28,1),
    test_data[6][4].reshape(1,28,28,1),
    test_data[7][4].reshape(1,28,28,1),
    test_data[8][4].reshape(1,28,28,1)
    )
predict = tf.squeeze(predict,axis=0)
predict *= 255
plt.imshow(predict,cmap='gray')
plt.axis("off")
plt.show()
