# Image Classification Project - TODO List

## Completed Tasks
- Implemented FastAPI backend for image classification training.
- Created endpoints for uploading images per class.
- Implemented asynchronous background training for three models:
  - Logistic Regression
  - Random Forest
  - Convolutional Neural Network (CNN) using TensorFlow/Keras (CNNTrainer).
- Integrated CNNTrainer class to build, train, and predict using a CNN model.
- Setup training status tracking and API endpoint.
- Image preprocessing and augmentation pipeline implemented.
- Model saving to 'models/cnn_model.h5' path for CNN.

## Next Steps / Improvements
- Add input validation and better error handling in API endpoints.
- Implement persistent storage for training metrics and models.
- Create endpoint(s) to perform predictions on new images after training.
- Add authentication/authorization for API access.
- Improve dataset management: support deleting/modifying uploaded images.
- Add support for uploading images in bulk or archives.
- Create frontend UI to upload images, start training, and see results.
- Implement logging and monitoring for training process.
- Add unit and integration tests for backend and trainers.
- Optimize CNN model parameters and training process.
- Dockerize the application for easy deployment.

## Testing
- Verify all API endpoints work end-to-end with proper responses.
- Test with different image datasets to confirm pipeline stability.
- Measure and improve model accuracy.

## Documentation
- Add detailed README with setup, usage, and API docs.
- Document code with docstrings and comments.
