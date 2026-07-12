from datasets import load_dataset
import tensorflow as tf
from tensorflow import keras
import numpy as np
import Architecture
import os

#HyperParameters
Epochs = 10

train_data = {i:np.load(f"data//train_{i}.npy") for i in range(10)}
test_data = {i:np.load(f"data//test_{i}.npy") for i in range(10)}
val_data = {i:np.load(f"data//val_{i}.npy") for i in range(10)}
def create_dataset_from(data):
    dataset = tf.data.Dataset.from_tensor_slices((
        data[0],
        data[1],
        data[2],
        data[3],
        data[4],
        data[5],
        data[6],
        data[7],
        data[8],
        data[9]
        ))
    dataset = dataset.shuffle(6000).batch(32).prefetch(tf.data.AUTOTUNE)
    return dataset
train_dataset = create_dataset_from(train_data)
test_dataset = create_dataset_from(test_data)
val_dataset = create_dataset_from(val_data)

def train_loop(dataset,model,loss_fn,optimizer):
    total_loss = 0.0
    print("TrainingLoop")
    for idx,(p0,p1,p2,p3,p4,p5,p6,p7,p8,target) in enumerate(dataset):
        with tf.GradientTape() as tape:
            prediction = model(
                p0,p1,p2,p3,
                p4,p5,p6,p7,p8
                )
            loss = loss_fn(target,prediction)
            total_loss += float(loss)
            grads = tape.gradient(loss,model.trainable_variables)
            optimizer.apply_gradients(zip(grads,model.trainable_variables))
        if idx%100==99:
            total_loss /= 100
            print(f"step{idx}=>total loss:{total_loss}")
            total_loss = 0
def test_loop(dataset,model,loss_fn):
    total_loss = 0.0
    for p0,p1,p2,p3,p4,p5,p6,p7,p8,target in dataset:
        prediction = model(
            p0,p1,p2,p3,
            p4,p5,p6,p7,p8
            )
        loss = loss_fn(target,prediction)
        total_loss += float(loss)
    total_loss /= len(dataset)
    print(f"TestingLoop=>total loss:{total_loss}")
def validation_loop(dataset,model,loss_fn,early_stopper):
    total_loss = 0
    for p0,p1,p2,p3,p4,p5,p6,p7,p8,target in dataset:
        prediction = model(
            p0,p1,p2,p3,
            p4,p5,p6,p7,p8
            )
        loss = loss_fn(target,prediction)
        total_loss += float(loss)
    total_loss /= len(dataset)
    print(f"validation loop=>total loss:{total_loss}")
    return early_stopper.should_stop(total_loss)
class EarlyStopper:
    def __init__(self,min_delta=0.01,patience=5):
        self.min_delta = min_delta
        self.patience = patience
        self.counter = 0
        self.best_validation_loss = float('inf')
    def should_stop(self,total_loss):
        if total_loss<=self.best_validation_loss-self.min_delta:
            self.best_validation_loss=total_loss
            self.counter=0
        else :
            self.counter += 1
            if self.counter>=self.patience:
                return True
        return False

model = Architecture2.PatternRecognizer()
if os.path.exists("2-weights.weights.h5"):
    dummy = [tf.zeros((1,28,28,1),dtype=tf.float32) for _ in range(9)]
    _ = model(*dummy)
    model.load_weights("2-weights.weights.h5")
    print("Weights loaded")
lr_scheduler = keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=1e-3,
    decay_steps=5000,
    decay_rate=0.5,
    staircase=True
    )
optimizer = keras.optimizers.Adam(
    learning_rate = lr_scheduler
    )
loss_fn = keras.losses.MeanSquaredError()
early_stopper = EarlyStopper()
for epoch in range(Epochs):
    print(f"Epoch {epoch+1}\n_____________________")
    train_loop(train_dataset,model,loss_fn,optimizer)
    test_loop(test_dataset,model,loss_fn)
    if validation_loop(val_dataset,model,loss_fn,early_stopper):
        print("Early stopping")
        break
print("model trained")
model.save_weights("2-weights.weights.h5")
print("Weights stored")
