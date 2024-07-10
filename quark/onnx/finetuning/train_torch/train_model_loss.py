#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from typing import Tuple, Any
import torch

from .train_model_param import TrainParameters

from quark.onnx.finetuning.create_torch.quant_base_ops import AdaroundConstants
import numpy as np


class TrainLoss:
    """
    Calculates the Reconstruction loss, and Rounding loss
    """

    @staticmethod
    def compute_recon_loss(quant_output: torch.Tensor, float_output: torch.Tensor) -> Any:
        """
        Compute Reconstruction Loss using Squared Frobenius Norm
        :param quant_output: Activation output from quantized wrapper module
        :param float_output: Activation output from original float module
        :return: reconstruction loss
        """
        recon_loss = (torch.norm(quant_output - float_output, p="fro", dim=1)**2).mean()

        return recon_loss

    @classmethod
    def compute_round_loss(cls, alpha: torch.Tensor, params: TrainParameters, cur_iter: int) -> Any:
        """
        Compute Rounding Loss (This is for Adaround optimization to learn weight rounding)
        :param alpha: parameter 'alpha' to be optimized, float32 tensor has same shape as weight tensor
        :param params: Optimization parameters for Adaround
        :param cur_iter: current iteration
        :return: rounding loss
        """
        if cur_iter < params.num_iterations * params.warm_start:
            # Warm Start duration
            round_loss: torch.Tensor = torch.tensor(0.0)
        else:
            # compute rectified sigmoid of parameter 'alpha' which maps it between zero and one
            h_alpha = torch.clamp(
                torch.sigmoid(alpha) * (AdaroundConstants.ZETA - AdaroundConstants.GAMMA) + AdaroundConstants.GAMMA, 0,
                1)

            # compute beta parameter to anneal the rounding loss
            beta = cls._compute_beta(params.num_iterations, cur_iter, params.beta_range, params.warm_start)

            # calculate regularization term - which ensures parameter to converge to exactly zeros and ones
            # at the end of optimization
            reg_term = torch.add(1, -(torch.add(2 * h_alpha, -1).abs()).pow(beta)).sum()

            # calculate the rounding loss
            round_loss = params.reg_param * reg_term

        return round_loss

    @staticmethod
    def _compute_beta(max_iter: int, cur_iter: int, beta_range: Tuple[float, float], warm_start: float) -> Any:
        """
        Compute beta parameter used in regularization function using cosine decay
        :param max_iter: total maximum number of iterations
        :param cur_iter: current iteration
        :param beta_range: range for beta decay (start_beta, end_beta)
        :param warm_start: warm up period, during which rounding loss has zero effect
        :return: parameter beta
        """
        assert cur_iter < max_iter, 'Current iteration should be less than total maximum number of iterations.'

        #  Start and stop beta for annealing of rounding loss (start_beta, end_beta)
        start_beta, end_beta = beta_range

        # iteration at end of warm start period, which is 20% of max iterations
        warm_start_end_iter = warm_start * max_iter

        # compute relative iteration of current iteration
        rel_iter = (cur_iter - warm_start_end_iter) / (max_iter - warm_start_end_iter)
        beta = end_beta + 0.5 * (start_beta - end_beta) * (1 + np.cos(rel_iter * np.pi))

        return beta
