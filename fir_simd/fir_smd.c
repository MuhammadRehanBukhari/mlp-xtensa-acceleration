#include <stdio.h>
#include <string.h>
#include <xtensa/tie/fir.h>

#define LEN 50
#define COEFF_NUM 8

short coeff[COEFF_NUM] = {-3, 4, -3, 2, 5, -1, 4, 8};
short input[LEN+COEFF_NUM];

int firOut_C[LEN+COEFF_NUM];
int firOut_MAC[LEN+COEFF_NUM];
int firOut_SIMD[LEN+COEFF_NUM];

void fir_C(short *in, int *out, int len)
{
    int i, j;
    for (i = 0; i < len+7; i++) {
        out[i] = 0;
        for (j = 0; j < 8; j++)
            out[i] += (int)in[i+7-j] * (int)coeff[j];
    }
}

void fir_MAC(short *in, int *out, int len)
{
    int i, j;
    for (i = 0; i < len+7; i++) {
        out[i] = 0;
        for (j = 0; j < 8; j++)
            FIR_MAC(out[i], in[i+7-j], coeff[j]);
    }
}

void fir_SIMD(short *in, int *out, int len)
{
    VR_fir *vc = (VR_fir*)coeff;
    VR_fir slice;
    int i;
    for (i = 0; i < len+7; i++) {
        memcpy(&slice, &in[i], 16);
        out[i] = FIR_MAC_SIMD(slice, *vc);
    }
}

int main()
{
    int i, errors;

    for (i = 0; i < LEN+COEFF_NUM; i++)
        input[i] = (short)i;

    fir_C(input, firOut_C, LEN);
    fir_MAC(input, firOut_MAC, LEN);
    fir_SIMD(input, firOut_SIMD, LEN);

    errors = 0;
    for (i = 0; i < LEN+7; i++) {
        if (firOut_C[i] != firOut_MAC[i]) {
            printf("MAC mismatch at %d\n", i);
            errors++;
        }
        if (firOut_C[i] != firOut_SIMD[i]) {
            printf("SIMD mismatch at %d: C=%d SIMD=%d\n",
                   i, firOut_C[i], firOut_SIMD[i]);
            errors++;
        }
    }

    if (errors == 0) printf("No errors!\n");
    else printf("%d errors!\n", errors);

    return 0;
}
