import Utils
import numpy as np
from Architecture import Digit9Generator
from tensorflow import keras

learning_rate = 1e-3
Epochs = 10

train_data,test_data,val_data = Utils.load_data()

train_dataset = Utils.create_dataset_from(train_data)
val_dataset = Utils.create_dataset_from(val_data)

optimizer = keras.optimizers.Adam(
    learning_rate = learning_rate
    )

model = Digit9Generator()

Utils.load_weights(model)

model.compile(
    optimizer=optimizer,
    loss=keras.losses.MeanSquaredError()
    )

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
        ),
    keras.callbacks.ModelCheckpoint(
        'weights.weights.h5',
        save_best_only=True,
        save_weights_only=True
        ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6
        )
    ]

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=Epochs,
    callbacks=callbacks
    )

print("Model trained")
