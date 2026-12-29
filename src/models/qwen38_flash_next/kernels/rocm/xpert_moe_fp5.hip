// The routed-expert kernels for ROCmFP5 blocks (file type 141): the same source
// as xpert_moe.hip with the decoder of the 5.25-bit form, under names of their
// own. superroc_xpert_moe_ffn48 calls it; see the note at the top of that file.
#define SUPERROC_XPERT_FP5 1
#define SUPERROC_XPERT_SPACE xpert_fp5
#define superroc_xpert_narrow93_rows superroc_xpert_narrow93_rows_fp5
#define superroc_xpert_control93 superroc_xpert_control93_fp5
#define superroc_xpert_moe_supported superroc_xpert_moe_supported_fp5
#define superroc_xpert_moe_ffn superroc_xpert_moe_ffn_fp5
#define superroc_xpert_pack48 superroc_xpert_pack48_fp5
#define superroc_xpert_moe_ffn48 superroc_xpert_moe_ffn48_fp5
#define superroc_xpert_moe50 superroc_xpert_moe50_fp5
#define superroc_xpert_placed_gu superroc_xpert_placed_gu_fp5
#define superroc_xpert_placed_down superroc_xpert_placed_down_fp5
#define superroc_xpert_placed_both superroc_xpert_placed_both_fp5

#include "xpert_moe.hip"
