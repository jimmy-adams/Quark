#
# Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import torch
from torch.fx import GraphModule, Node
from quark.torch.quantization.graph.optimization.utils import _copy_node_meta_info
from quark.torch.quantization.graph.torch_utils import is_clip_node, is_cat_node, is_call_module_node, \
    is_hardsigmoid_node, ADD_OPS, SUB_OPS
from quark.torch.quantization.graph.optimization.opt_pass_manager import OptPassBase
from quark.torch.quantization.tensor_quantize import ScaledFakeQuantize, FreezedScaledFakeQuantize
from typing import Union, List
from quark.shares.utils.log import ScreenLogger

logger = ScreenLogger(__name__)
__all__ = [
    "ConvertClip2ReLUQOPass", "ApplyConstrain2ConcatQOPass", "AlignSingleInOutOpScaleQOPass", "AdjustShiftReadQOPass",
    "ConvertHardSigmoidDpuVersionQOPass"
]
#  TODO haoliang
#    "AdjustShiftWriteQOPass", "AdjustShiftCutQOPass",
#    "AdjustShiftBiasQOPass", "AdjustHardSigmoidQOPass",
#    "AdjustShiftSwishQOPass"


def _get_quantizer_scale_pos(quantizer: Union[ScaledFakeQuantize, FreezedScaledFakeQuantize]) -> float:
    '''
    For a quantizer(ScaledFakeQuantize, FreezedScaledFakeQuantize)
    examples:
        scale:  0.5    -> pos = 1   as: 1 / (2**1) = 0.5
        scale:  0.0625 -> pos = 4   as: 1 / (2 ** 4) = 0.0625
    pos = log_2(1 / scale)
    NOTE: only applies for pow of 2 format scale
    '''
    scale = quantizer.scale.detach().clone()
    pos = torch.log2(1 / scale).item()
    if pos % 1 != 0:
        logger.warning("Note that Quantizer's scale: {} is not format of powof2".format(scale.item()))
    return pos


def _check_contain_quantizer(m: GraphModule, n: Node) -> bool:
    if (not is_call_module_node(n)) or (not isinstance(getattr(
            m, n.target), (FreezedScaledFakeQuantize, ScaledFakeQuantize))):  # type:ignore[arg-type]
        logger.warning("Node: {} not contain quantizer, please check".format(n.name))
        return False
    return True


def _is_has_one_user_and_followed_quantizer(m: GraphModule, n: Node) -> bool:
    if len(n.users) != 1 or (not _check_contain_quantizer(m, next(iter(n.users)))):
        logger.warning("node: {} user num != 1 or not followed by quantizer node, \
                        Please check whether meet the quant demand.".format(n.name))
        return False
    return True


# def _checke_skip_or_no_quant(n: Node) -> bool:
#     '''
#     Before applying hard ware constrain, we need to check the demand node meets the requirements.
#     '''
#     # 1. if annotate as skip quant
#     condition_1 = n.meta['skip_quant'] if 'skip_quant' in n.meta else False
#     # 2. if node's output_qspec is None
#     condition_2 = n.meta['quantization_annotation'].output_qspec is None if ('quantization_annotation' in n.meta) \
#         and isinstance(n.meta['quantization_annotation'], QuantizationAnnotation) else False  # if no annotation, we can not fully trust annotation's info
#     # 3. if node's input_qspec is None
#     condition_3 = len(n.meta['quantization_annotation'].input_qspec_map) == 0 if ('quantization_annotation' in n.meta) \
#         and isinstance(n.meta['quantization_annotation'], QuantizationAnnotation) else False  # if no annotation, we can not fully trust annotation's info
#     return condition_1 or condition_2 or condition_3


class ConvertClip2ReLUQOPass(OptPassBase):
    '''
    This is a post-quantization optimization.
    after quantization, we get a model as follows:
        ...
        x = torch.clip(x, clip_min=num1, clip_max=num2)
        x = fake_quantizer(x)
        ...
        x = torch.clip(x, clip_min=num3, clip_max=num4)
        x = other_type_layer(x) # not fake_quantizer
    post quant optimization:
        the clip that satisfies some condition can be transferred to ReLU layer:
            1. following a fake quantizer layer
            2. clip_min =  0
    '''

    def requires(self, graph_module: GraphModule) -> None:
        pass

    def call(self, m: GraphModule) -> GraphModule:
        '''
        convert a clip layer to relu layer
        (only activate under condition that relu can be act as clip)
        '''
        to_delete_node = []
        for n in m.graph.nodes:
            if (not is_clip_node(n)) or (not _is_has_one_user_and_followed_quantizer(m, n)):
                continue
            clip_node = n
            clip_min, clip_max = clip_node.args[1], clip_node.args[2]
            if isinstance(clip_min, Node) or isinstance(clip_max, Node):
                raise NotImplementedError("clip node's min/max are not float, found Node")
            # condition check
            if clip_min < 0:
                continue  # could not be replaced with Relu
            input_activation_node = clip_node.args[0]
            to_delete_node.append(clip_node)
            with m.graph.inserting_after(input_activation_node):
                relu_node = m.graph.create_node(
                    'call_function',
                    torch.ops.aten.relu_.default,  # type: ignore[attr-defined]
                    (input_activation_node, ),
                    {})
                # NOTE modify the node's meta info
                _copy_node_meta_info(org_node=clip_node, target_node=relu_node)
                clip_node.replace_all_uses_with(relu_node)
        if len(to_delete_node):
            logger.info("Totally replace ops.aten.clip to ops.aten.relu count:\t{}.".format(len(to_delete_node)))
            [m.graph.erase_node(node) for node in to_delete_node]
            m.graph.eliminate_dead_code()
            m.recompile()
        return m


class ApplyConstrain2ConcatQOPass(OptPassBase):
    '''
    This is a post-quantization optimization.
    after quantization, we get a model as follows:
        ...
        x1 = self.fake_quantizer_1(x1)   # with scale_1
        x2 = self.fake_quantizer_1(x2)   # with scale_2
        cat = torch.ops.aten.cat.default([x1, x2], 1)
        cat_quant = self.fake_quantizer_2(cat)   # with scale_3
        ...
    Align concat op's inputs and output pos:
        inputs' quantizer scales should be same with concat's output scale
        if inputs's quantizer scales diff with concat's output scale,
        we select and modify them to the max scale
            e.g. scale1: 0.5 scale_2: 0.25 scale_3: 0.5 -> all scale will be 0.5
    NOTE: This strategy is align with quark/onnx/refine.py: manager.align_concat()
    '''

    def requires(self, graph_module: GraphModule) -> None:
        pass

    def call(self, m: GraphModule) -> GraphModule:
        '''
        1. find the concat node
        2. check the input's quant scale and output quant scale
        '''
        for n in m.graph.nodes:
            if (not is_cat_node(n)) or (not _is_has_one_user_and_followed_quantizer(m, n)):
                continue
            need_change = False
            cat_node = n
            # Session 1: get the max scale from inputs & outputs quantizer
            output_node = next(iter(cat_node.users))  # output_node should be quantizer
            output_quantizer = getattr(m, output_node.target)
            if output_quantizer.scale.numel() != 1:
                logger.warning("In quantizer Node {} scale is not a scale num, Skip apply this strategy".format(
                    output_node.name))
                continue
            scale_list = [output_quantizer.scale.item()]

            skip_optimize_this_concat = False
            for input_node in cat_node.args[0]:
                if not _check_contain_quantizer(m, input_node):
                    skip_optimize_this_concat = True
                    continue
                input_quantizer = getattr(m, input_node.target)
                if input_quantizer.scale.numel() != 1:
                    skip_optimize_this_concat = True
                    continue
                scale_list.append(input_quantizer.scale.item())
            if skip_optimize_this_concat:
                logger.warning("Skip apply this strategy for cat node: {}".format(cat_node.name))
                continue
            if len(set(scale_list)) != 1:
                need_change = True
                max_scale = max(scale_list)
            if not need_change:
                continue

            # Session2: if need change, change quantizer's scale
            if output_quantizer.scale.item() != max_scale:
                logger.info("Node: {} output quantizer: {} scale change from {} to {}".format(
                    cat_node.name, output_node.name, output_quantizer.scale.item(), max_scale))
                output_quantizer.scale.fill_(max_scale)
            for input_node in cat_node.args[0]:
                input_quantizer = getattr(m, input_node.target)
                if input_quantizer.scale.item() != max_scale:
                    logger.info("Node: {} input quantizer: {} scale change from {} to {}".format(
                        cat_node.name, input_node.name, input_quantizer.scale.item(), max_scale))
                    input_quantizer.scale.fill_(max_scale)
        return m


# TODO may meed run multi times
class AlignSingleInOutOpScaleQOPass(OptPassBase):
    '''
    This is a post-quantization optimization.
    after quantization, we get a model as follows:
        ...
        x1 = self.fake_quantizer_1(x1)   # with scale_1
        max_pool = torch.ops.aten.max_pool.default(x1)
        x2 = self.fake_quantizer_1(max_pool)   # with scale_1
        ...
    Align Single Input & Output quantizer's scale:
        scale_1 should be same as scale_1e, and value should be  max(scale_1, scale_2)

    NOTE: This strategy is similar to quark/onnx/refine.py: align_slice, align_pool, align_pad

    '''

    def __init__(self, op: List[torch._ops.OpOverload]) -> None:
        self.target_op = op

    def requires(self, graph_module: GraphModule) -> None:
        pass

    def call(self, m: GraphModule) -> GraphModule:
        '''
        1. fine the target op node
        2. check the input's quant scale and output quant scale
        '''
        for n in m.graph.nodes:
            if (not (n.op == "call_function"
                     and n.target in self.target_op)) or (not _is_has_one_user_and_followed_quantizer(m, n)):
                continue
            need_change = False
            target_op_node = n
            # Session 1: get the max scale from inputs & outputs
            output_node = next(iter(target_op_node.users))
            input_node = target_op_node.args[0]
            if (not _check_contain_quantizer(m, input_node)):
                logger.warning("Please check Node: {} is not quantizer Node".format(input_node.name))
                continue
            output_quantizer = getattr(m, output_node.target)
            input_quantizer = getattr(m, input_node.target)
            if output_quantizer.scale.numel() != 1 or input_quantizer.scale.numel() != 1:
                logger.warning(
                    "At present, for AMD NPU, only support Per-Tensor quantization, Please close hw optimization")
                continue
            scale_list = [output_quantizer.scale.item(), input_quantizer.scale.item()]

            if len(set(scale_list)) != 1:
                need_change = True
                max_scale = max(scale_list)
            if not need_change:
                continue

            # Session 2: if need change modify the scale
            if output_quantizer.scale.item() != max_scale:
                logger.info("Node: {} output quantizer: {} scale change from {} to {}".format(
                    target_op_node.name, output_node.name, output_quantizer.scale.item(), max_scale))
                output_quantizer.scale.fill_(max_scale)
            if input_quantizer.scale.item() != max_scale:
                logger.info("Node: {} input quantizer: {} scale change from {} to {}".format(
                    target_op_node.name, input_node.name, input_quantizer.scale.item(), max_scale))
                input_quantizer.scale.fill_(max_scale)
        return m


# TODO may meed run multi times
class AdjustShiftReadQOPass(OptPassBase):
    '''
    This is a post-quantization optimization.
    shift_read = max(input_quant_pos) - min(ipos)
    This strategy is applied for Add and Sub opeartion
    NPU compiler constraints of shift_read:
    1. 0 <= shift_read <= 7
    NOTE: align with quark/onnx/refine.py: adjust_shift_read
    '''

    def __init__(self) -> None:
        self.min_sr = 0
        self.max_sr = 7

    def requires(self, graph_module: GraphModule) -> None:
        pass

    def call(self, m: GraphModule) -> GraphModule:
        '''
        1. fine the target op node
        2. check the input's quant scale and output quant scale
        '''
        for n in m.graph.nodes:
            if (not (n.op == "call_function"
                     and n.target in ADD_OPS + SUB_OPS)) or (not _is_has_one_user_and_followed_quantizer(m, n)):
                continue
            add_or_sub_node = n
            input_node_1, input_node_2 = add_or_sub_node.args[0], add_or_sub_node.args[1]
            if (not _check_contain_quantizer(m, input_node_1)) or (not _check_contain_quantizer(m, input_node_2)):
                logger.warning("Node: {} input is not all quantizer".format(add_or_sub_node.name))
                continue

            # Session 1: get the max scale from inputs & outputs
            input_quantizer_1 = getattr(m, input_node_1.target)
            input_quantizer_2 = getattr(m, input_node_2.target)
            if input_quantizer_1.scale.numel() != 1 or input_quantizer_2.scale.numel() != 1:
                logger.warning(
                    "At present, for AMD NPU, only support Per-Tensor quantization, Please close hw optimization")
                continue
            input_pos1 = _get_quantizer_scale_pos(input_quantizer_1)
            input_pos2 = _get_quantizer_scale_pos(input_quantizer_2)
            iposes = [input_pos1, input_pos2]

            sr = max(iposes) - min(iposes)
            new_sr = None
            if sr > self.max_sr:
                new_sr = self.max_sr
            if new_sr is not None:
                new_ipos_max = min(iposes) + new_sr
                modify_quantizer = input_quantizer_1 if input_pos1 == max(iposes) else input_quantizer_2
                modify_quantizer_name = input_node_1.name if input_pos1 == max(iposes) else input_node_2.name
                logger.info("Node: {} input quantizer: {} scale change from {} to {}".format(
                    add_or_sub_node.name, modify_quantizer_name, modify_quantizer.scale.item(), 1 / (2**new_ipos_max)))
                modify_quantizer.scale.fill_(1 / (2**new_ipos_max))
        return m


# TODO may meed run multi times
"""
class AdjustShiftWriteQOPass(OptPassBase):
    # todo NEED CHECK
    '''
    This is a post-quantization optimization.
    Adjust the shift write of node.
    For Add:
    shift_write = min(ipos) - opos
    NPU compiler constraints of shift_write:
    1. -7 <= shift_write <= 25

    For Mul:
    shift_write = sum(ipos) - opos
    NPU compiler constraints of shift_write:
    1. 0 <= shift_write <= 32

    NOTE: align with quark/onnx/refine.py: adjust_shift_write
    '''

    def requires(self, graph_module: GraphModule) -> None:
        pass

    def call(self, m: GraphModule) -> GraphModule:
        for n in m.graph.nodes:
            if not (n.op == "call_function" and n.target in  ADD_OPS + MUL_OPS):
                continue
            add_or_mul_node = n
            if _checke_skip_or_no_quant(add_or_mul_node):
                logger.warning("Skip, as node: {} marked as skip quant".format(add_or_mul_node.name))
                continue

            input_node_1 = add_or_mul_node.args[0]
            input_node_2 = add_or_mul_node.args[1]
            assert len(add_or_mul_node.users) == 1, "After quant, node: {} output should be quantier".format(add_or_mul_node.name)
            output_node = next(iter(add_or_mul_node.users))
            if (not _check_contain_quantizer(m, input_node_1)) or \
                (not _check_contain_quantizer(m, input_node_2)) or\
                    (not _check_contain_quantizer(m, output_node)):
                continue
            input_quantizer_1 = getattr(m, input_node_1.target)
            input_quantizer_2 = getattr(m, input_node_2.target)
            output_quantizer = getattr(m, output_node.target)
            assert input_quantizer_1.scale.numel() == 1 and input_quantizer_2.scale.numel() == 1\
                and output_quantizer.scale.numel() == 1, "For DPU version, only support Per-Tensor quantization, Please close hw optimization"
            input_pos1 = _get_quantizer_scale_pos(input_quantizer_1)
            input_pos2 = _get_quantizer_scale_pos(input_quantizer_2)
            output_pos = _get_quantizer_scale_pos(output_quantizer)
            inputposes = [input_pos1, input_pos2]

            if n.target in ADD_OPS:
                '''
                shift_write = min(ipos) - opos
                NPU compiler constraints of shift_write:
                1. -7 <= shift_write <= 25
                '''
                id_min = np.argmin(inputposes)
                sw = inputposes[id_min] - output_pos
                min_sw, max_sw = -7, 25

                new_sw = None
                if sw > max_sw:
                    new_sw = max_sw
                elif sw < min_sw:
                    new_sw = min_sw

                if new_sw is not None:
                    new_opos = inputposes[id_min] - new_sw
            elif n.target in MUL_OPS:
                '''
                For Mul:
                shift_write = sum(ipos) - opos
                NPU compiler constraints of shift_write:
                1. 0 <= shift_write <= 32
                '''
                sw = sum(inputposes) - output_pos
                min_sw, max_sw = 0, 32
                new_sw = None
                if sw > max_sw:
                    new_sw = max_sw
                elif sw < min_sw:
                    new_sw = min_sw

                if new_sw is not None:
                    new_opos = sum(inputposes) - new_sw
            if new_sw is not None:
                logger.info("Node: {} output quantizer: {} scale change from {} to {}".
                        format(add_or_mul_node.name, output_node.name, output_quantizer.scale.item(), 1 / (2 ** new_opos)))
                output_quantizer.scale.fill_(1 / (2 ** new_opos))

        return m
"""
# TODO align with Quark ONNX may only apply for conv/linear not transpose
# NOTE as even QuantConv, input quantizer is outof the Module, diff with eager mode
# NOTE TODO usually if have ReLu, no quantizer between Conv and Relu
"""
class AdjustShiftCutQOPass(OptPassBase):

    '''
        Adjust the shift cut of nodes.

        shift_cut = wpos + ipos - opos

        DPU compiler constraints of shift_cut:
        1. 0 <= shift_cut <= 16

    NOTE: align with quark/onnx/refine.py: adjust_shift_cut
    '''


    def requires(self, graph_module: GraphModule) -> None:
        pass

    def _is_conv_node(self, m: GraphModule, n: Node) -> None:
        cond_1 = n.op == "call_function" and n.target in  LINEAR_OPS + CONV2D_OPS
        cond_2 = n.op == "call_module" and isinstance(getattr(m, n.target), QUANT_CONV_LIKE_MODULE)
        return cond_1 or cond_2

    def call(self, m: GraphModule) -> GraphModule:
        for n in m.graph.nodes:
            if not self._is_conv_node(m, n):
                continue
            conv_like_node = n
            if _checke_skip_or_no_quant(conv_like_node):
                logger.warning("Skip, as node: {} marked as skip quant".format(conv_like_node.name))
                continue

            input_node = conv_like_node.args[0]
            assert len(conv_like_node.users) == 1, "After quant, node: {} output should be quantier".format(conv_like_node.name)
            output_node = next(iter(conv_like_node.users))

            if (not _check_contain_quantizer(m, input_node)) or\
                    (not _check_contain_quantizer(m, output_node)):
                continue
            input_quantizer = getattr(m, input_node.target)
            output_quantizer = getattr(m, output_node.target)
            if conv_like_node.op == "call_function":
                weight_node = conv_like_node.args[1]
                if not _check_contain_quantizer(m, weight_node):
                    continue
                weight_quantizer = getattr(m, weight_node.target)
            else:
                weight_quantizer = getattr(m, conv_like_node.target)._weight_quantizer
            if weight_quantizer is None:
                logger.warning("Convlike Node: {} not contain weight quantizer, please check".format(conv_like_node.name))
                continue

            assert input_quantizer.scale.numel() == 1 and output_quantizer.scale.numel() == 1 and \
                weight_quantizer.scale.numel() == 1, "For DPU version, only support Per-Tensor quantization, Please close hw optimization"
            min_sc = 0
            max_sc = 16
            input_pos = _get_quantizer_scale_pos(input_quantizer)
            output_pos = _get_quantizer_scale_pos(output_quantizer)
            weight_pos = _get_quantizer_scale_pos(weight_quantizer)
            sc = weight_pos + input_pos - output_pos
            new_sc = None
            if sc < min_sc:
                new_sc = min_sc
            elif sc > max_sc:
                new_sc = max_sc

            if new_sc is not None:
                new_wpos = new_sc + output_pos - input_pos
                logger.info("Node: {} weight quantizer scale change from {} to {}".
                        format(conv_like_node.name, weight_quantizer.scale.item(), 1 / (2 ** new_wpos)))
                weight_quantizer.scale.fill_(1 / (2 ** new_wpos))
        return m
"""
# TODO align with Quark ONNX may only apply for conv/linear not transpose
# NOTE as even QuantConv, input quantizer is outof the Module, diff with eager mode
# NOTE TODO usually if have ReLu, no quantizer between Conv and Relu
"""
class AdjustShiftBiasQOPass(OptPassBase):
    '''
        Adjust the shift bias of node.

        shift_bias = wpos + ipos - bpos

        DPU compiler constraints of shift_bias:
        1. min(0, -(24 - (8 + shift_cut))) <= shift_bias <= 15
    NOTE: align with quark/onnx/refine.py: adjust_shift_bias
    '''

    def requires(self, graph_module: GraphModule) -> None:
        pass

    def _is_conv_node(self, m: GraphModule, n: Node) -> None:
        cond_1 = n.op == "call_function" and n.target in  LINEAR_OPS + CONV2D_OPS
        cond_2 = n.op == "call_module" and isinstance(getattr(m, n.target), QUANT_CONV_LIKE_MODULE)
        return cond_1 or cond_2

    def call(self, m: GraphModule) -> GraphModule:
        for n in m.graph.nodes:
            if not self._is_conv_node(m, n):
                continue
            conv_like_node = n
            if _checke_skip_or_no_quant(conv_like_node):
                logger.warning("Skip, as node: {} marked as skip quant".format(conv_like_node.name))
                continue

            input_node = conv_like_node.args[0]
            assert len(conv_like_node.users) == 1, "After quant, node: {} output should be quantier".format(conv_like_node.name)
            output_node = next(iter(conv_like_node.users))

            if (not _check_contain_quantizer(m, input_node)) or\
                    (not _check_contain_quantizer(m, output_node)):
                continue
            input_quantizer = getattr(m, input_node.target)
            output_quantizer = getattr(m, output_node.target)
            if conv_like_node.op == "call_function":
                weight_node = conv_like_node.args[1]
                bias_node = conv_like_node.args[2] if len(conv_like_node.args) >=3 else None
                if (not _check_contain_quantizer(m, weight_node)) or bias_node is None or \
                    (not _check_contain_quantizer(m, bias_node)):
                    logger.warning("Node: {} not contain weight/bias quantizer.".format(conv_like_node.name))
                    continue
                weight_quantizer = getattr(m, weight_node.target)
                bias_quantizer = getattr(m, bias_node.target)
            else:
                weight_quantizer = getattr(m, conv_like_node.target)._weight_quantizer
                bias_quantizer = getattr(m, conv_like_node.target)._bias_quantizer
            if weight_quantizer is None or bias_quantizer is None:
                logger.warning("Convlike Node: {} not contain weight/bias quantizer, please check".format(conv_like_node.name))
                continue

            assert input_quantizer.scale.numel() == 1 and output_quantizer.scale.numel() == 1 and \
                weight_quantizer.scale.numel() == 1 and bias_quantizer.scale.numel() == 1, "For DPU version, only support Per-Tensor quantization, Please close hw optimization"

            input_pos = _get_quantizer_scale_pos(input_quantizer)
            output_pos = _get_quantizer_scale_pos(output_quantizer)
            weight_pos = _get_quantizer_scale_pos(weight_quantizer)
            bias_pos = _get_quantizer_scale_pos(bias_quantizer)

            shift_cut = weight_pos + input_pos - output_pos
            min_sb = min(0, -(24 - (8 + shift_cut)))

            max_sb = 15
            shift_bias = weight_pos + input_pos - bias_pos

            new_sb = None
            if shift_bias < min_sb:
                new_sb = min_sb
            elif shift_bias > max_sb:
                new_sb = max_sb

            if new_sb is not None:
                new_bpos = weight_pos + input_pos - new_sb
                logger.info("Node: {} bias quantizer scale change from {} to {}".
                        format(conv_like_node.name, bias_quantizer.scale.item(), 1 / (2 ** new_bpos)))
                bias_quantizer.scale.fill_(1 / (2 ** new_bpos))
        return m
"""
# NOTE TODO if not check_hard_sigmoid_condition(node):
"""
class AdjustHardSigmoidQOPass(OptPassBase):
    '''
        Adjust quantize info of HardSigmoid nodes.
        DPU compiler constraints for HardSigmoid:
        1. input pos of HardSigmoid >= 0 && <= 15
        2. output pos of HardSigmoid >= 7
        3. shift_sigmoid >= 0 && shift_sigmoid <= 31 where
            shift_sigmoid = 14 + 'input pos' - ' output pos'

    NOTE: align with quark/onnx/refine.py: adjust_hard_sigmoid
    '''

    def requires(self, graph_module: GraphModule) -> None:
        pass

    def call(self, m: GraphModule) -> GraphModule:
        for n in m.graph.nodes:
            if not is_hardsigmoid_node(n):
                continue
            hardsigmoid_node = n
            if _checke_skip_or_no_quant(hardsigmoid_node):
                logger.warning("Skip, as node: {} marked as skip quant".format(hardsigmoid_node.name))
                continue

            input_node = hardsigmoid_node.args[0]
            assert len(hardsigmoid_node.users) == 1, "After quant, node: {} output should be quantier".format(hardsigmoid_node.name)
            output_node = next(iter(hardsigmoid_node.users))

            if (not _check_contain_quantizer(m, input_node)) or\
                    (not _check_contain_quantizer(m, output_node)):
                continue
            input_quantizer = getattr(m, input_node.target)
            output_quantizer = getattr(m, output_node.target)

            assert input_quantizer.scale.numel() == 1 and output_quantizer.scale.numel() == 1, "For DPU version, only support Per-Tensor quantization, Please close hw optimization"

            ipos = _get_quantizer_scale_pos(input_quantizer)  # input_pos
            opos = _get_quantizer_scale_pos(output_quantizer)  # output_pos

            new_ipos = ipos if ipos > 0 else 0
            new_ipos = new_ipos if new_ipos <= 15 else 15

            new_opos = opos if opos > 7 else 7
            shift_sigmoid = 14 + new_ipos - new_opos   # will not bigger than 31 now
            new_opos = new_opos if shift_sigmoid > 0 else 14 + new_ipos

            if  new_ipos != ipos:
                logger.info("Node: {} inpput quantizer scale change from {} to {}".
                        format(hardsigmoid_node.name, input_quantizer.scale.item(), 1 / (2 ** new_ipos)))
                input_quantizer.scale.fill_(1 / (2 ** new_ipos))
            if new_opos != opos:
                logger.info("Node: {} outputbias quantizer scale change from {} to {}".
                        format(hardsigmoid_node.name, output_quantizer.scale.item(), 1 / (2 ** new_opos)))
                output_quantizer.scale.fill_(1 / (2 ** new_opos))
        return m
"""
# NOTE TODO if not check_hard_sigmoid_condition(node):
# NOTE TODO _belong_to_swish
"""
class AdjustShiftSwishQOPass(OptPassBase):
    '''
        Adjust the shift of Swish layer's Multiply op.
        shift_swish = 'input 0 pos' + 'input 1 pos' - 'output pos'
        DPU compiler constraints of shift_swish:
          1. 0 <= shift_swish <= 15
    NOTE: align with quark/onnx/refine.py: adjust_shift_swish
    '''

    def requires(self, graph_module: GraphModule) -> None:
        pass

    def call(self, m: GraphModule) -> GraphModule:
        for n in m.graph.nodes:
            if not (n.op == "call_function" and n.target in MUL_OPS):
                continue

            mul_node = n
            if _checke_skip_or_no_quant(mul_node):
                logger.warning("Skip, as node: {} marked as skip quant".format(mul_node.name))
                continue

            input_node = mul_node.args[0]
            assert len(mul_node.users) == 1, "After quant, node: {} output should be quantier".format(mul_node.name)
            output_node = next(iter(mul_node.users))

            if (not _check_contain_quantizer(m, input_node)) or\
                    (not _check_contain_quantizer(m, output_node)):
                continue
            input_quantizer = getattr(m, input_node.target)
            output_quantizer = getattr(m, output_node.target)

            assert input_quantizer.scale.numel() == 1 and output_quantizer.scale.numel() == 1, "For DPU version, only support Per-Tensor quantization, Please close hw optimization"

            ipos = _get_quantizer_scale_pos(input_quantizer)  # input_pos
            opos = _get_quantizer_scale_pos(output_quantizer)  # output_pos

            new_ipos = ipos if ipos > 0 else 0
            new_ipos = new_ipos if new_ipos <= 15 else 15

            new_opos = opos if opos > 7 else 7
            shift_sigmoid = 14 + new_ipos - new_opos   # will not bigger than 31 now
            new_opos = new_opos if shift_sigmoid > 0 else 14 + new_ipos

            if  new_ipos != ipos:
                logger.info("Node: {} inpput quantizer scale change from {} to {}".
                        format(mul_node.name, input_quantizer.scale.item(), 1 / (2 ** new_ipos)))
                input_quantizer.scale.fill_(1 / (2 ** new_ipos))
            if new_opos != opos:
                logger.info("Node: {} outputbias quantizer scale change from {} to {}".
                        format(mul_node.name, output_quantizer.scale.item(), 1 / (2 ** new_opos)))
                output_quantizer.scale.fill_(1 / (2 ** new_opos))
        return m
"""


class ConvertHardSigmoidDpuVersionQOPass(OptPassBase):
    '''
        Convert HardSigmoid to DPU version.

    NOTE: quark/onnx/simulate_dpu.py convert_hard_sigmoid_to_dpu_version
    '''

    def __init__(self) -> None:
        self.hard_sigmoid_scale = (2731. / 16384.) / (1. / 6.)

    def requires(self, graph_module: GraphModule) -> None:
        pass

    def call(self, m: GraphModule) -> GraphModule:
        for n in m.graph.nodes:
            if (not is_hardsigmoid_node(n)) or (not _is_has_one_user_and_followed_quantizer(m, n)):
                continue
            hardsigmoid_node = n
            input_node = hardsigmoid_node.args[0]
            output_node = next(iter(hardsigmoid_node.users))
            if (not _check_contain_quantizer(m, input_node)):
                logger.warning("Node: {} input is not all quantizer".format(hardsigmoid_node.name))
                continue
            input_quantizer = getattr(m, input_node.target)
            output_quantizer = getattr(m, output_node.target)
            if input_quantizer.scale.numel() != 1 or output_quantizer.scale.numel() != 1:
                logger.warning(
                    "At present, for AMD NPU, only support Per-Tensor quantization, Please close hw optimization")
                continue

            # insert the Mul node after the hardsigmoid node
            with m.graph.inserting_after(hardsigmoid_node):
                mul_node = m.graph.create_node(
                    'call_function',
                    torch.ops.aten.mul.Tensor,  # type: ignore[attr-defined]
                    (None, self.hard_sigmoid_scale),
                    {})
                # NOTE modify the node's meta info
                _copy_node_meta_info(org_node=hardsigmoid_node, target_node=mul_node)
                mul_node.meta["skip_quant"] = True  # NOTE this is post quant strategy, so set to True
                hardsigmoid_node.replace_all_uses_with(mul_node)
                mul_node.update_arg(0, hardsigmoid_node)

                logger.info("Found HardSigmoid node: {}Convert to DPU version. Mul with scale: {}".format(
                    hardsigmoid_node.name, self.hard_sigmoid_scale))

        m.graph.eliminate_dead_code()
        m.recompile()
        return m
