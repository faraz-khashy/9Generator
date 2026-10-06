9Generator

A deep learning project for generating handwritten digit 9 based on the handwriting style learned from digits 0–8.

Overview

The goal of this project is to investigate whether a neural network can learn the handwriting characteristics of a writer from their existing digits and use that information to generate the missing digit 9.

Unlike a conventional MNIST classification task, the objective here is image generation rather than simply predicting a digit class.

The project was developed iteratively through multiple versions, with changes to the model architecture, training process, and other components being tracked using Git.

Main Idea

Given handwritten examples of digits:

0  1  2  3  4  5  6  7  8

the model attempts to learn the underlying handwriting style and generate:

9

The intended idea is that the generated "9" should resemble the handwriting style present in the other digits.

Dataset

The project uses the MNIST handwritten digit dataset as the primary source of handwritten digit images.

The dataset contains grayscale images of handwritten digits from "0" to "9".

For this project, digits "0–8" are used as the available handwriting information, while digit "9" is treated as the target that the model should generate.

Technologies

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- MNIST
- Git / GitHub

Project Versions

The project was developed through several iterations.

Version 0.1

Initial implementation of the idea and baseline model.

Version 0.2

Improved the model and training process based on observations from the first version.

Version 1.0

Further improvements and corrections to produce the final version of the project.

The Git history contains the development process between these versions.

Results

Example generated outputs can be added here.

<!-- Add your result images below -->[Input handwriting examples]

        ↓

     9Generator

        ↓

[Generated digit 9]

Installation

Clone the repository:

git clone https://github.com/faraz-khashy/9Generator.git
cd 9Generator

Create a virtual environment:

python -m venv venv

Activate it on Linux:

source venv/bin/activate

Install the required dependencies:

pip install -r requirements.txt

Running the Project

The exact scripts and commands may differ between project versions.

Refer to the corresponding version's source files for the training and generation process.

Project Structure

A simplified structure of the project is:

9Generator/
│
├── README.md
├── requirements.txt
│
├── Version 1/
│   └── ...
│
├── Version 2/
│   └── ...
│
└── Version 3/
    └── ...

«The actual structure may vary between versions.»

Future Work

Possible directions for further development include:

- Improving the quality of generated digits
- Experimenting with different neural network architectures
- Improving the representation of handwriting style
- Evaluating the generated digits quantitatively
- Experimenting with more advanced generative models
- Exploring GAN- or diffusion-based approaches
- Testing the approach on handwriting outside the MNIST dataset

What I Learned

Through this project, I explored several practical aspects of deep learning development, including:

- Designing and modifying neural network architectures
- Preparing and preprocessing image datasets
- Training neural networks with TensorFlow/Keras
- Choosing and debugging loss functions
- Evaluating generated outputs
- Iteratively improving a machine learning model
- Using Git and GitHub to track the development of an ML project

Author

Faraz Khashy

Computer Engineering student interested in Artificial Intelligence, Machine Learning, and Deep Learning.
