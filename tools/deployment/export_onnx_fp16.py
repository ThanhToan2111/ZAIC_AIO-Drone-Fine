"""
DEIMv2: Real-Time Object Detection Meets DINOv3
Copyright (c) 2025 The DEIMv2 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
D-FINE: Redefine Regression Task of DETRs as Fine-grained Distribution Refinement
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))

import torch
import torch.nn as nn

from engine.core import YAMLConfig


def main(args):
    """main
    """
    cfg = YAMLConfig(args.config, resume=args.resume)

    if 'HGNetv2' in cfg.yaml_cfg:
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        if 'ema' in checkpoint:
            state = checkpoint['ema']['module']
        else:
            state = checkpoint['model']

        # NOTE load train mode state -> convert to deploy mode
        cfg.model.load_state_dict(state)

    else:
        # raise AttributeError('Only support resume to load model.state_dict by now.')
        print('not load model.state_dict, use default init state dict...')

    class Model(nn.Module):
        def __init__(self, ) -> None:
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    model = Model()

    # -- Handling Device and Precision --
    # FP16 trace usually requires CUDA because many Half ops are not implemented on CPU
    device = torch.device("cuda" if args.fp16 and torch.cuda.is_available() else "cpu")
    model.to(device)

    if args.fp16:
        print("Converting model to FP16...")
        model.half()
    
    model.eval() 
    # -----------------------------------

    img_size = cfg.yaml_cfg["eval_spatial_size"]
    
    # Prepare inputs on the correct device
    data = torch.rand(1, 3, *img_size).to(device) # Reduced batch size to 1 for standard export
    size = torch.tensor([img_size]).to(device)

    if args.fp16:
        data = data.half()
        # Note: 'size' (orig_target_sizes) usually remains Int/Long, so we do not cast it to half.

    # Run dummy inference to verify
    _ = model(data, size)

    dynamic_axes = {
        'images': {0: 'N', },
        'orig_target_sizes': {0: 'N'}
    }

    if args.resume:
        output_file = args.resume.replace('.pth', '.onnx')
        if args.fp16:
            output_file = output_file.replace('.onnx', '_fp16.onnx')
    else:
        output_file = 'model_fp16.onnx' if args.fp16 else 'model.onnx'

    print(f"Exporting to {output_file}...")

    torch.onnx.export(
        model,
        (data, size),
        output_file,
        input_names=['images', 'orig_target_sizes'],
        output_names=['labels', 'boxes', 'scores'],
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        verbose=False,
        do_constant_folding=True,
    )

    if args.check:
        import onnx
        onnx_model = onnx.load(output_file)
        onnx.checker.check_model(onnx_model)
        print('Check export onnx model done...')

    if args.simplify:
        import onnx
        import onnxsim
        dynamic = True
        # Use the actual shape of the dummy data for simplification
        input_shapes = {'images': data.shape, 'orig_target_sizes': size.shape} if dynamic else None
        
        print(f"Simplifying with input shapes: {input_shapes}")
        onnx_model_simplify, check = onnxsim.simplify(output_file, test_input_shapes=input_shapes)
        onnx.save(onnx_model_simplify, output_file)
        print(f'Simplify onnx model {check}...')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', default='configs/dfine/dfine_hgnetv2_l_coco.yml', type=str, )
    parser.add_argument('--resume', '-r', type=str, )
    parser.add_argument('--opset', type=int, default=17,)
    parser.add_argument('--check',  action='store_true')
    parser.add_argument('--simplify',  action='store_true')
    # Added argument for FP16
    parser.add_argument('--fp16', action='store_true', help="Export model in FP16 (half precision)")
    
    args = parser.parse_args()
    main(args)