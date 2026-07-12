from datasets import load_dataset
import numpy as np

dataset = load_dataset('ylecun/mnist')

train_data = {i:[] for i in range(10)}
test_data = {i:[] for i in range(10)}
val_data = {i:[] for i in range(10)}

for sample in dataset['train']:
    train_data[sample['label']].append(np.array(sample['image']))
for sample in dataset['test'].select(range(5000)):
    test_data[sample['label']].append(np.array(sample['image']))
for sample in dataset['test'].select(range(5000,10000)):
    val_data[sample['label']].append(np.array(sample['image']))

min_train_samples = min(len(train_data[i]) for i in range(10))
min_test_samples = min(len(test_data[i]) for i in range(10))
min_val_samples = min(len(val_data[i]) for i in range(10))

for i in range(10):
    train_data[i] = np.array(train_data[i][:min_train_samples],dtype=np.float32)
    test_data[i] = np.array(test_data[i][:min_test_samples],dtype=np.float32)
    val_data[i] = np.array(val_data[i][:min_val_samples],dtype=np.float32)
    train_data[i] /= 255.0
    test_data[i] /= 255.0
    val_data[i] /= 255.0
    train_data[i] = train_data[i].reshape(-1,28,28,1)
    test_data[i] = test_data[i].reshape(-1,28,28,1)
    val_data[i] = val_data[i].reshape(-1,28,28,1)
    np.save(f"data/train_{i}.npy",train_data[i])
    np.save(f"data/test_{i}.npy",test_data[i])
    np.save(f"data/val_{i}.npy",val_data[i])
print("Data loaded!")
