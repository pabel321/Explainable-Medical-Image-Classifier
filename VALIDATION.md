# Repository Validation

The delivered source code was checked with:

```bash
python -m compileall -q src scripts tests
pytest -q
```

Result at packaging time:

```text
4 passed
```

The tests cover:

- CNN output shape
- Last convolutional layer discovery
- Image-quality warnings
- Checkpoint loading
- Prediction probability range
- Grad-CAM generation and overlay size
- FastAPI health behavior when a checkpoint is missing

Full dataset training was not run while packaging the repository. Therefore, no trained checkpoint or claimed model score is included. Run the training and evaluation commands to generate honest results on your computer.
