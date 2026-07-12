import Utils
import numpy as np
from Architecture import Digit9Generator
import matplotlib.pyplot as plt

train_data,test_data,val_data = Utils.load_data()

random_index = np.random.randint(0,len(test_data)-1)

model = Digit9Generator()
Utils.load_weights(model)

images = np.stack(
    [test_data[i][random_index] for i in range(9)],
    axis = 0
    )

images = np.expand_dims(images,axis=0)

prediction = model(images,training=False)

prediction = prediction.numpy()

prediction *= 255

plt.imshow(prediction.squeeze(),cmap='gray')

print(prediction)

plt.show()
