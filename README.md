
# Automated Object Classification

Automated Object Classification is a deep learning project for classifying objects in images. This repository provides scripts, models, and data for dataset creation, preprocessing, training, and testing. It is designed for easy setup and use by the community.


## Directory Structure

```
Automated-Object-Classification/
├── Project-Description.pdf         # Project overview document
├── Report.pdf                     # Detailed project report
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── dataset/
│   ├── labels.csv                 # Dataset labels
│   ├── annotations/               # Annotation files
│   ├── images/                    # Raw images
│   ├── processed_images/          # Preprocessed images
├── model/
│   ├── architecture.png           # Model architecture diagram
│   ├── model.h5                   # Trained model file
│   ├── training_history.png       # Training history plot
├── results/
│   ├── logs/                      # Training and testing logs
│   ├── test_result.png            # Test results on provided data
│   ├── test_result_own.png        # Test results on custom data
└── src/
   ├── preprocessing.py           # Data preprocessing script
   ├── train.py                   # Model training script
   ├── test.py                    # Model testing script
```


## Getting Started

### 1. Clone the repository

```sh
git clone https://github.com/r-hedayati/Automated-Object-Classification.git
cd Automated-Object-Classification
```

### 2. Install dependencies

```sh
pip install -r requirements.txt
```

### 3. Prepare the dataset

- Place your images in `dataset/images/`.
- Update or add labels in `dataset/labels.csv`.

### 4. Preprocess the data

```sh
python src/preprocessing.py
```

### 5. Train the model

```sh
python src/train.py
```

### 6. Test the model

```sh
python src/test.py
```

## Usage

Modify the scripts in `src/` as needed for your dataset and classification task. Results and logs will be saved in the `results/` directory.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for improvements, bug fixes, or new features.

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Contact

For questions or contributions, please open an issue or submit a pull request.