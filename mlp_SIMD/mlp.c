#include "mlp.h"
#include <xtensa/tie/mlp_tie.h>
#include "activations.h"
#include "weights_w1.h"
#include "weights_w2.h"
#include "biases.h"
#include "reference_output.h"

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
    int32_t fc1[HIDDEN];
    int8_t hidden[HIDDEN];

    /*
     * Step 1: FC1
     * input -> hidden pre-activation
     */
    for (i = 0; i < HIDDEN; i++) {
        VR_mlp vacc[1];
        int32_t acc_buf[4] = {0, 0, 0, 0};
        vacc[0] = ld_VR_mlp((const VR_mlp *)acc_buf, 0);

        for (j = 0; j < IN_SIZE; j += 4) {
            VR_mlp va[1], vb[1];
            int8_t a_buf[4] = { in[j], in[j+1], in[j+2], in[j+3] };
            int8_t b_buf[4] = { W1[i][j], W1[i][j+1], W1[i][j+2], W1[i][j+3] };
            va[0]   = ld_VR_mlp((const VR_mlp *)a_buf, 0);
            vb[0]   = ld_VR_mlp((const VR_mlp *)b_buf, 0);
            vacc[0] = MLP_MAC16(vacc[0], va[0], vb[0]);
        }

        int32_t res[4];
        st_VR_mlp(vacc[0], (VR_mlp *)res, 0);
        fc1[i] = b1[i] + res[0] + res[1] + res[2] + res[3];
    }

    /*
     * Step 2: ReLU
     * hidden pre-activation -> hidden activation
     */
    for (i = 0; i < HIDDEN; i++) {
        // Hint: Optimize here
        hidden[i] = relu(fc1[i]);
    }

    /*
     * Step 3: FC2
     * hidden activation -> output
     */
    for (i = 0; i < OUT_SIZE; i++) {
        VR_mlp vacc[1];
        int32_t acc_buf[4] = {0, 0, 0, 0};
        vacc[0] = ld_VR_mlp((const VR_mlp *)acc_buf, 0);

        for (j = 0; j < HIDDEN; j += 4) {
            VR_mlp va[1], vb[1];
            int8_t a_buf[4] = { hidden[j], hidden[j+1], hidden[j+2], hidden[j+3] };
            int8_t b_buf[4] = { W2[i][j], W2[i][j+1], W2[i][j+2], W2[i][j+3] };
            va[0]   = ld_VR_mlp((const VR_mlp *)a_buf, 0);
            vb[0]   = ld_VR_mlp((const VR_mlp *)b_buf, 0);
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
