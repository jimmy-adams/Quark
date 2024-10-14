#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import torch


def OSSCAR_fastprune(W, XTX, XTY, num_cin, num_sp, update_iter=1):

    DEV = W.device
    Wtype = W.dtype
    totp, num_cout = W.shape
    ksize = int(totp / num_cin)

    XTX_inv = torch.linalg.inv(XTX)

    num_prune = torch.sum(torch.abs(torch.sum(torch.sum(W.reshape(num_cin, ksize, num_cout), axis=2), axis=1)) <= 1e-12)
    prune_list = torch.abs(torch.sum(torch.sum(W.reshape(num_cin, ksize, num_cout), axis=2), axis=1)) <= 1e-12

    if num_prune:
        upd_idx = torch.cat([torch.arange(i * ksize, (i + 1) * ksize) for i in range(num_cin) if prune_list[i]])
        XTX_inv[upd_idx, :] = 0
        XTX_inv[:, upd_idx] = 0

    W = XTX_inv @ XTY

    if int(num_cin - num_sp - num_prune) <= 0:
        upd_it = 0
    else:
        upd_it = int((num_cin - num_sp - num_prune) / update_iter)
        if upd_it == 0:
            upd_it = 1
        quo, rem = divmod(int(num_cin - num_sp - num_prune), int(upd_it))
        update_ten = torch.full((upd_it, ), quo, dtype=torch.int).to(DEV)
        update_ten[:rem] += 1

    for i1 in range(upd_it):

        obj_mat = torch.zeros_like(W)
        if ksize > 1:
            for i2 in range(num_cin):
                if prune_list[i2]:
                    continue
                obj_mat[i2 * ksize:(i2 + 1) *
                        ksize, :] = torch.linalg.inv(XTX_inv[i2 * ksize:(i2 + 1) * ksize, i2 * ksize:(i2 + 1) *
                                                             ksize]) @ W[i2 * ksize:(i2 + 1) * ksize, :] / 2
        else:
            obj_mat = (1 / (prune_list + torch.diag(XTX_inv)))[:, None] * W / 2

        obj_cha = W * obj_mat
        obj_cha = obj_cha.reshape(num_cin, ksize, num_cout)
        obj_sum = torch.sum(torch.sum(obj_cha, axis=2), axis=1)

        idx = torch.argsort(obj_sum + 1e20 * (prune_list))

        upd_idx = torch.cat([torch.arange(idx[i] * ksize, (idx[i] + 1) * ksize) for i in range(update_ten[i1])])

        Xinv_tmp = torch.linalg.inv(XTX_inv[upd_idx[:, None], upd_idx])

        W -= XTX_inv[:, upd_idx] @ Xinv_tmp @ W[upd_idx, :]
        W = W.reshape(num_cin, ksize, num_cout)
        W[idx[:update_ten[i1]], :, :] = 0
        W = W.reshape(totp, num_cout)

        XTX_inv -= XTX_inv[:, upd_idx] @ Xinv_tmp @ XTX_inv[upd_idx, :]
        XTX_inv[upd_idx, :] = 0
        XTX_inv[:, upd_idx] = 0

        prune_list[idx[:update_ten[i1]]] = True

    W_sol = torch.zeros_like(W)
    nzi = torch.nonzero(W[:, 0], as_tuple=True)[0]
    W_sol[nzi, :] = torch.linalg.inv(XTX[nzi[:, None], nzi]) @ XTY[nzi, :]

    return W_sol, torch.sum(-W_sol * XTY + (1 / 2) * W_sol * (XTX @ W_sol))
