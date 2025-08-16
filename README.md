# Automatic Rubbish Classification Project

## Overview

This project focuses on building an image classifier to automatically categorize different types of rubbish for recycling purposes. The model is implemented using TensorFlow and Keras, and leverages convolutional neural networks (CNNs) to recognize objects in images.  

The main goals of the project were:  

- Efficiently load and preprocess a dataset of rubbish images.  
- Build and train a baseline CNN model for classification.  
- Mitigate overfitting using data augmentation and dropout.  
- Improve generalization to accurately classify new, unseen images.  

## Dataset

The dataset consists of images of different types of rubbish (e.g., plastic, paper, metal, glass). Images are organized into folders by class.  

### Preprocessing

- Images were resized to `180x180` pixels.  
- RGB channel values were rescaled to the `[0, 1]` range.  
- Data augmentation was applied using random flips, rotations, and zooms to increase dataset variability.  

## Model Architecture

The model is a `tf.keras.Sequential` CNN with the following components:  

- Three convolutional blocks (`Conv2D`) with max pooling (`MaxPooling2D`).  
- A fully connected layer (`Dense`) with 128 units and ReLU activation.  
- Dropout layers to reduce overfitting.  
- Input data includes both rescaled and augmented images.  

## Training

- Optimizer: `Adam`  
- Loss function: `SparseCategoricalCrossentropy`  
- Metrics: Accuracy on training and validation sets  

Training used an 80/20 train/validation split, and buffered prefetching was applied to optimize data loading.  

## Results

- Initial baseline model showed overfitting, with a large gap between training and validation accuracy.  
- Applying data augmentation and dropout improved generalization and validation performance.  
- The final model is able to classify rubbish images with significantly better accuracy, suitable for further integration into an automated recycling system.  

## Usage

1. Clone the repository.  
2. Organize your dataset with separate folders for each class.  
3. Run the preprocessing and training scripts.  
4. Evaluate the model on new images to classify types of rubbish.  

## Dependencies

- Python 3.x  
- TensorFlow 2.x  
- NumPy  
- Matplotlib (for plotting metrics)  

## License

This project is for educational and research purposes.
