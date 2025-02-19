# Brain Tumor Detection

This project is a web application for detecting brain tumors from MRI images using a pre-trained ResNet50 model.

## Project Structure

Brain-Tumor-Detection/
├── app.py                     # Main application file to run the web app
├── Brain-Tumor-Images/        # Directory containing images for training and testing
│   ├── Testing/               # Directory for testing images
│   │   ├── glioma/           # Images of glioma tumors
│   │   ├── meningioma/       # Images of meningioma tumors
│   │   ├── notumor/          # Images with no tumors
│   │   └── pituitary/        # Images of pituitary tumors
│   └── Training/              # Directory for training images
│       ├── glioma/           # Images of glioma tumors
│       ├── meningioma/       # Images of meningioma tumors
│       ├── notumor/          # Images with no tumors
│       └── pituitary/        # Images of pituitary tumors
├── models/                    # Directory for storing trained models
│   └── bt_resnet50_model.keras # The trained model file
├── requirements.txt           # File listing the dependencies for the project
├── static/                    # Directory for static files (CSS, JS, images)
│   └── photos/                # Subdirectory for photos
├── templates/                 # Directory for HTML templates
│   ├── error.html             # Template for error pages
│   ├── index.html             # Main page template
│   └── result.html            # Template for displaying results
├── trainmodel.py              # Script for training the model
└── README.md                  # Documentation file for the project


## Installation

1. Clone the repository:
   
    git clone https://github.com/yourusername/Brain-Tumor-Detection.git
    cd Brain-Tumor-Detection
   
3. Create a virtual environment and activate it:
    
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
  

4. Install the required packages:
   
    pip install -r requirements.txt
   

## Usage

1. Run the Flask application:

    python app.py

2. Open your web browser and go to  http://127.0.0.1:5000 .

3. Upload an MRI image to get the prediction.

## Project Files

- `app.py`: The main Flask application file.
- `Brain-Tumor-Images/`: Directory containing training and testing images.
- `models/bt_resnet50_model.keras`: Pre-trained ResNet50 model for brain tumor detection.
- `requirements.txt`: List of required Python packages.
- `static/photos/`: Directory for storing uploaded photos.
- `templates/`: HTML templates for the web application.
- `trainmodel.py`: Script for training the model (if applicable).

## Templates

- `index.html`: The main page where users can upload MRI images.
- `result.html`: The result page displaying the prediction.
- `error.html`: The error page displayed when something goes wrong.

## Download Dataset : https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

## Requirements

- Flask==2.0.2
- Werkzeug==2.0.2
- tensorflow==2.6.0
- Pillow==8.4.0
- numpy==1.21.4

## License

This project is licensed under the MIT License.
