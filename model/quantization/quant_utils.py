import torch

QMIN = -127
QMAX = 127


def calculate_scale(x):

    max_abs = x.abs().max().item()

    if max_abs == 0:
        return 1.0

    return max_abs / QMAX


def quantize_int8(x, scale):

    q = torch.round(x / scale)

    q = torch.clamp(q, QMIN, QMAX)

    return q.to(torch.int8)


def dequantize_int8(x_q, scale):

    return x_q.to(torch.float32) * scale


def quantize_bias(bias, input_scale, weight_scale):

    bias_scale = input_scale * weight_scale

    q = torch.round(
        bias.to(torch.float64) / bias_scale
    )

    q = torch.clamp(
        q,
        -(2**31),
        2**31 - 1
    )

    return q.to(torch.int32)


if __name__ == "__main__":

    x = torch.tensor([
        -2.0, -1.0, -0.5,
         0.0,  0.5,  1.0, 2.0
    ])

    scale = calculate_scale(x)

    x_q = quantize_int8(x, scale)

    x_dq = dequantize_int8(x_q, scale)

    error = torch.abs(x - x_dq)

    print("Original:", x)
    print("Scale:", scale)
    print("INT8:", x_q)
    print("Reconstructed:", x_dq)
    print("Mean Error:", error.mean().item())
    print("Max Error:", error.max().item())
