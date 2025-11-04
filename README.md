# Distributed Training with TensorFlow

This project demonstrates distributed training implementation using TensorFlow's `MultiWorkerMirroredStrategy`. It trains a Convolutional Neural Network (CNN) on the MNIST dataset using multiple workers for faster and more efficient training.

## Project Structure

- `main.py`: Contains the main training script with distributed strategy implementation
- `mnist.py`: Contains helper functions for dataset preparation and model architecture
- `C3W3_Colab_Lab1_Distributed_Training.ipynb`: Jupyter notebook with interactive examples and explanations

## Features

- Distributed training using `MultiWorkerMirroredStrategy`
- CNN model implementation for MNIST digit classification
- Dynamic batch size scaling based on number of workers
- Automated dataset preparation and normalization

## Technical Details

### Model Architecture
- Input Layer: 28x28 pixels (MNIST image size)
- Convolutional Layer: 32 filters, 3x3 kernel, ReLU activation
- Flatten Layer
- Dense Layer: 128 units, ReLU activation
- Output Layer: 10 units (one for each digit)

### Training Configuration
- Per Worker Batch Size: 64
- Global Batch Size: Scales with number of workers
- Optimizer: SGD with learning rate 0.001
- Loss Function: Sparse Categorical Crossentropy
- Training Steps per Epoch: 70
- Epochs: 3

## Requirements

- TensorFlow 2.x
- NumPy
- Python 3.x

## Setup and Execution

1. Ensure TensorFlow is installed:
```bash
pip install tensorflow numpy
```

2. Set up the TF_CONFIG environment variable for each worker. Example format:
```python
{
    "cluster": {
        "worker": ["localhost:12345", "localhost:23456"]
    },
    "task": {
        "type": "worker",
        "index": 0
    }
}
```

3. Run the training script:
```bash
python main.py
```

## How It Works

The project uses TensorFlow's distributed training capabilities to train a model across multiple workers:

1. Each worker loads a portion of the dataset
2. The global batch size is calculated based on the number of workers
3. The model is created within the distributed strategy scope
4. Training is synchronized across all workers automatically

## Performance

The distributed training implementation offers several benefits:
- Reduced training time through parallelization
- Efficient resource utilization across multiple workers
- Automatic gradient synchronization between workers