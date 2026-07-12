import Utils
from Architecture import Digit9Generator
from tensorflow import keras

train_data,test_data,val_data = Utils.load_data()

test_dataset = Utils.create_dataset_from(test_data)

model = Digit9Generator()

Utils.load_weights(model)

optimizer = keras.optimizer.Adam(
    learning_rate = 1e-3
    )

model.compile(
    optimizer=optimizer,
    loss=keras.losses.MeanSquaredError()
    )

test_loss = model.evaluate(test_dataset)
