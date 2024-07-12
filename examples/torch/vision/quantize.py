#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import argparse
import os
import time
import torch
import torch.nn as nn
import torch.optim
from torchvision import datasets
from torch.utils.data import DataLoader, Subset
import torch.fx
from torch._export import capture_pre_autograd_graph
import torchvision.transforms as transforms
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import QuantizationSpec, QuantizationConfig, Config
from quark.torch.quantization.config.type import Dtype, QSchemeType, ScaleType, RoundType, QuantizationMode
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver

from quark.torch.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', default='/group/modelzoo/test_dataset/Imagenet/', help='Data set directory.')
parser.add_argument('--model_name', default='resnet18', choices=['mobilenetv2', 'resnet18'], help='Model to be used.')
parser.add_argument('--pretrained', default=None, help='Pre trained model weights')
parser.add_argument('--workers', default=4, type=int, help='Number of data loading workers to be used.')
parser.add_argument('--train_batch_size', default=128, type=int, help='Batch size for training.')
parser.add_argument('--val_batch_size', default=128, type=int, help='Batch size for validation.')
parser.add_argument('--display_freq', default=100, type=int, help='Display training metrics every n steps.')
parser.add_argument('--save_dir', default='./quant_result', help='Directory to save trained models.')
parser.add_argument('--gpus', type=str, default='0', help='gpu ids to be used for training, seperated by commas')
parser.add_argument("--model_export",
                    help="Model export format",
                    default=None,
                    choices=[None, "torch_compile", "onnx", "torch_save"])
parser.add_argument('--export_dir', default=None, help='Dir to save export onnx model.')
args, _ = parser.parse_known_args()


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def prepare_data_loaders(data_path, device='cpu', is_quant=True, calib_length=10000):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    valdir = os.path.join(data_path, 'validation')
    dataset_test = datasets.ImageFolder(
        valdir,
        transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ]))

    def calibration_collate_fn(batch):
        '''Dataset for calibration, without label
        '''
        inputs, _ = zip(*batch)
        inputs = torch.stack(inputs).to(device)
        return inputs

    if is_quant:
        dataset_test = Subset(dataset_test, list(range(min(calib_length, len(dataset_test)))))
        collate_fn = calibration_collate_fn
        num_worker = 0
    else:
        collate_fn = None
        num_worker = args.workers
    test_sampler = torch.utils.data.SequentialSampler(dataset_test)

    data_loader_test = DataLoader(dataset_test,
                                  batch_size=args.val_batch_size,
                                  sampler=test_sampler,
                                  collate_fn=collate_fn,
                                  num_workers=num_worker)
    return data_loader_test


def validate(val_loader, model, criterion, device, full_test=0):
    model.eval()
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(len(val_loader), [batch_time, losses, top1, top5], prefix='Test: ')
    if not isinstance(model, nn.DataParallel):
        model = model.to(device)

    with torch.no_grad():
        end = time.time()
        for i, (images, target) in enumerate(val_loader):
            # Input for Prepared model must be fixed, to avoid the last batch
            if full_test is not True and target.shape[0] != args.val_batch_size:
                print("Break val, batch size: ", images.shape[0], " expected size: ", args.val_batch_size, "batch: ", i)
                model.train()
                break
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            # compute output
            output = model(images)
            loss = criterion(output, target)

            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), images.size(0))
            top1.update(acc1[0], images.size(0))
            top5.update(acc5[0], images.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.display_freq == 0:
                progress.display(i)

        print(' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'.format(top1=top1, top5=top5))
    return top1.avg


def accuracy(output, target, topk=(1, )):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].flatten().float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def load_model(model_name):
    assert model_name in ["mobilenetv2", "resnet18"], "model must be one of [mobilenetv2, resnet18]"
    from torchvision.models import resnet18, mobilenet_v2
    model = resnet18(pretrained=False) if model_name == "resnet18" else mobilenet_v2(pretrained=False)
    if args.pretrained is not None:
        state_dict = torch.load(args.pretrained)
        model.load_state_dict(state_dict)
    return model


def get_graph_module(float_model, example_inputs):
    '''
    Using PyTorch official API to get the GraphModule
    '''
    logger.info("Start to capture program...")
    try:
        model = capture_pre_autograd_graph(float_model, example_inputs)
        logger.info("Get graph module successfully.")
        return model
    except Exception as e:
        logger.exception(f"Pytorch internal error: {str(e)}")


def main():
    print('Used arguments:', args)
    device_ids = None if args.gpus == "" else [int(i) for i in args.gpus.split(",")]
    device = f"cuda:{device_ids[0]}" if device_ids is not None and len(device_ids) > 0 else "cpu"
    if device_ids is None:
        device = 'cpu'

    # Init dummy input, dataset, float model
    example_inputs = (torch.rand(args.train_batch_size, 3, 224, 224).to(device), )
    val_loader = prepare_data_loaders(args.data_dir, device, is_quant=True, calib_length=args.train_batch_size * 10)
    float_model = load_model(args.model_name).to(device)
    criterion = nn.CrossEntropyLoss().to(device)

    # Init quantization config and instance quantizer
    INT8_PER_TENSER_SPEC = QuantizationSpec(dtype=Dtype.int8,
                                            qscheme=QSchemeType.per_tensor,
                                            observer_cls=PerTensorMinMaxObserver,
                                            symmetric=True,
                                            scale_type=ScaleType.float,
                                            round_method=RoundType.half_even,
                                            is_dynamic=False)
    quant_config = QuantizationConfig(input_tensors=INT8_PER_TENSER_SPEC,
                                      output_tensors=INT8_PER_TENSER_SPEC,
                                      weight=INT8_PER_TENSER_SPEC,
                                      bias=INT8_PER_TENSER_SPEC)
    quant_config = Config(global_quant_config=quant_config, quant_mode=QuantizationMode.fx_graph_mode)
    quantizer = ModelQuantizer(quant_config)
    # prepare the torch.fx.GraphModule
    graph_model = get_graph_module(float_model, example_inputs)

    # optimize GraphModule and insert quantizer
    quantized_model = quantizer.quantize_model(graph_model, val_loader)

    # validate the verfication result after quantization
    val_loader = prepare_data_loaders(args.data_dir, device, is_quant=False)
    # acc1 = validate(val_loader, quantized_model, criterion, device)

    # Export quantized model to onnx or torch.compile optimized model
    if args.model_export is not None:
        freezeded_model = quantizer.freeze(quantized_model)
        if args.model_export == "onnx":
            from quark.torch import ModelExporter
            from quark.torch.export.config.custom_config import DEFAULT_EXPORTER_CONFIG
            config = DEFAULT_EXPORTER_CONFIG
            exporter = ModelExporter(config=config, export_dir=args.export_dir)
            example_inputs = (torch.rand(args.train_batch_size, 3, 224, 224).to(device), )
            exporter.export_onnx_model(freezeded_model, example_inputs[0])
        elif args.model_export == "torch_save":
            # save session
            example_inputs = (next(iter(val_loader))[0].to(device),)
            model_file_path = os.path.join(args.export_dir, args.model_name + "_quantized.pth")
            exported_model = torch.export.export(freezeded_model, example_inputs)
            torch.export.save(exported_model, model_file_path)
        elif args.model_export == "torch_compile":
            print("\nCalling PyTorch 2 torch.compile...")
            # Note: The model after torch.compile may not be able to export to other format
            freezeded_model = torch.compile(freezeded_model)


if __name__ == '__main__':
    main()
