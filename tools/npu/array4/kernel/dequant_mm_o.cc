// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// SPDX-License-Identifier: MIT

#include "dequant_mm_acc16.h"

extern "C" {
void dequant_mm_o(bf16 *y_acc, uint8 *x_ping, uint8 *x_pong, uint8 *qw_e, uint8 *qw_o,
                  uint8 *w_e, uint8 *w_o, int *K_div_k, int *rtp_act, bf16 *tab_a) {
    dequant_mm_acc16<false>(y_acc, x_ping, x_pong, qw_e, qw_o, w_e, w_o, K_div_k, rtp_act, tab_a);
}
}
