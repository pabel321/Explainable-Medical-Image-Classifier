import torch

from xray_ml.models import create_model, last_conv_layer


def test_simple_cnn_output_shape() -> None:
    model = create_model("simple_cnn", num_classes=2)
    output = model(torch.randn(4, 3, 64, 64))
    assert output.shape == (4, 2)
    assert last_conv_layer(model).out_channels == 128
