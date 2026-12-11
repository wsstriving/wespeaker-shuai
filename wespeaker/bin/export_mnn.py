# Copyright (c) 2024, Chengdong Liang(liangchengdongd@qq.com)
# All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import subprocess

import MNN
import numpy as np
import onnxruntime as ort
import torch


def get_args(argv=None):
    parser = argparse.ArgumentParser(description='export your MNN model')
    parser.add_argument('--onnx_model', required=True, help='onnx model')
    parser.add_argument('--output_model', required=True, help='output file')
    parser.add_argument('--num_frames',
                        default=-1,
                        type=int,
                        help='fix number of frames')
    return parser.parse_args(argv)


def test_onnx_inference(in0, model_path):
    so = ort.SessionOptions()
    so.inter_op_num_threads = 1
    so.intra_op_num_threads = 1
    session = ort.InferenceSession(model_path, sess_options=so)
    output = session.run(output_names=['embs'], input_feed={'feats': in0})
    return output[0]


def test_mnn_inference(in0, model_path):
    config = {
        "precision": "high",
        "backend": 0,
        "numThread": 1,
    }

    rt = MNN.nn.create_runtime_manager((config, ))
    net = MNN.nn.load_module_from_file(model_path, ["feats"], ["embs"],
                                       runtime_manager=rt)

    input_tensor = MNN.expr.convert(in0, MNN.expr.NC4HW4)
    output_tensor = net.forward(input_tensor)
    output_tensor = MNN.expr.convert(output_tensor, MNN.expr.NCHW)
    return output_tensor.read()


def main(argv=None):
    args = get_args(argv)
    # 1. Convert ONNX to MNN safely without shell interpolation
    cmd = [
        "MNNConvert",
        "-f", "ONNX",
        "--modelFile", args.onnx_model,
        "--MNNModel", args.output_model,
        "--bizCode", "MNN",
    ]
    if args.num_frames > 0:
        cmd.append("--saveStaticModel")
    subprocess.run(cmd, check=True)
    print("Exported MNN model to ", args.output_model)

    # 2. Print model info
    subprocess.run(
        ["MNNConvert", "-f", "MNN", "--modelFile", args.output_model, "--info"],
        check=True,
    )

    # 3. Check numerical precision
    torch.manual_seed(0)
    num_frames = args.num_frames if args.num_frames > 0 else 200
    in0 = torch.rand(1, num_frames, 80, dtype=torch.float)
    mnn_out = test_mnn_inference(in0.numpy(), args.output_model)
    onnx_out = test_onnx_inference(in0.numpy(), args.onnx_model)
    if np.allclose(onnx_out, mnn_out, rtol=1e-05, atol=1e-02):
        print("Export mnn model successfully, "
              "and the output accuracy check passed!")
    else:
        print("Export mnn model successfully, but onnx and mnn have different"
              " outputs when given the same input, please check!")


if __name__ == "__main__":
    main()
