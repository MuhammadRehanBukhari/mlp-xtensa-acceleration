#include "mlp.h"
#include "activations.h"
#include "weights_w1.h"
#include "weights_w2.h"
#include "biases.h"
#include "reference_output.h"
#include <xtensa/tie/mlp_tie.h>
static int8_t W1_d0[HIDDEN][IN_SIZE]
    __attribute__((section(".dram0.data")));

static int8_t W2_d0[OUT_SIZE][HIDDEN]
    __attribute__((section(".dram0.data")));

static int8_t input_d1[IN_SIZE]
    __attribute__((section(".dram1.data")));

static int8_t hidden_d1[HIDDEN]
    __attribute__((section(".dram1.data")));

static int8_t clamp8(int32_t x)
{
    if (x > 127) return 127;
    if (x < -128) return -128;
    return (int8_t)x;
}

static int8_t relu(int32_t x)
{
    if (x < 0) x = 0;
    return clamp8(x >> 7);
}

/*
 * MLP structure:
 * Step 1: FC1
 * Step 2: ReLU
 * Step 3: FC2
 */
void mlp_C(int8_t *in, int32_t *out)
{
    int i, j;
    int32_t acc;

    /* Copy input into DMEM1 */
    for (i = 0; i < IN_SIZE; i++)
        input_d1[i] = in[i];

    /* Copy W1 into DMEM0 */
    for (i = 0; i < HIDDEN; i++)
        for (j = 0; j < IN_SIZE; j++)
            W1_d0[i][j] = W1[i][j];

    /* FC1: weights from DMEM0, activations from DMEM1 */
    for (i = 0; i < HIDDEN; i++) {
        VR_mlp vacc[1];
        int32_t acc_buf[4] = {0, 0, 0, 0};
        vacc[0] = ld_VR_mlp((const VR_mlp *)acc_buf, 0);

        for (j = 0; j < IN_SIZE; j += 4) {
            VR_mlp va[1], vb[1];
            va[0]   = ld_VR_mlp((const VR_mlp *)&input_d1[j], 0);
            vb[0]   = ld_VR_mlp((const VR_mlp *)&W1_d0[i][j], 0);
            vacc[0] = MLP_MAC16(vacc[0], va[0], vb[0]);
        }

        int32_t res[4];
        st_VR_mlp(vacc[0], (VR_mlp *)res, 0);
        acc = b1[i] + res[0] + res[1] + res[2] + res[3];

        /* MLP_RELU_QUANT replaces relu() function call */
        hidden_d1[i] = (int8_t)MLP_RELU_QUANT(acc);
    }

    /* Copy W2 into DMEM0 */
    for (i = 0; i < OUT_SIZE; i++)
        for (j = 0; j < HIDDEN; j++)
            W2_d0[i][j] = W2[i][j];

    /* FC2: weights from DMEM0, hidden from DMEM1 */
    for (i = 0; i < OUT_SIZE; i++) {
        VR_mlp vacc[1];
        int32_t acc_buf[4] = {0, 0, 0, 0};
        vacc[0] = ld_VR_mlp((const VR_mlp *)acc_buf, 0);

        for (j = 0; j < HIDDEN; j += 4) {
            VR_mlp va[1], vb[1];
            va[0]   = ld_VR_mlp((const VR_mlp *)&hidden_d1[j], 0);
            vb[0]   = ld_VR_mlp((const VR_mlp *)&W2_d0[i][j], 0);
            vacc[0] = MLP_MAC16(vacc[0], va[0], vb[0]);
        }

        int32_t res[4];
        st_VR_mlp(vacc[0], (VR_mlp *)res, 0);
        acc = b2[i];
        int k;
        for (k = 0; k < 4; k++) acc += res[k];
        out[i] = acc;
    }
}

int main()
{
    int i;
    int32_t out_run[OUT_SIZE];

    mlp_C(input, out_run);

    for (i = 0; i < OUT_SIZE; i++) {
        if (out_run[i] != ref_out[i]) {
            printf("Mismatch at %d: got %d expected %d\n", i, out_run[i], ref_out[i]);
            printf("ERROR!\n");
            return 1;
        }
    }

    printf("Results match.\n");
    return 0;
}
