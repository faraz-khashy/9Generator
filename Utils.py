import numpy as np
import os
import tensorflow as tf

def load_data():
    train_data = {i:np.load(f"data//train_{i}.npy") for i in range(10)}
    test_data = {i:np.load(f"data//test_{i}.npy") for i in range(10)}
    val_data = {i:np.load(f"data//val_{i}.npy") for i in range(10)}
    return train_data,test_data,val_data

def load_weights(model):
    if os.path.exists("weights.weights.h5"):
        dummy = tf.zeros((1,9,28,28,1),dtype=tf.float32)
        model(dummy)
        model.load_weights("weights.weights.h5")
        print("Weights loaded")

def create_dataset_from(data):
    images = np.stack([data[i] for i in range(9)],axis=1)
    dataset = tf.data.Dataset.from_tensor_slices((images,data[9]))
    dataset = dataset.shuffle(6000).batch(32).prefetch(tf.data.AUTOTUNE)
    return dataset
