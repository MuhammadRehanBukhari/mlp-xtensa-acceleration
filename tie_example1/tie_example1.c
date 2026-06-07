#include <stdio.h>
#include <xtensa/tie/tie_example1.h>

#define LEN 10

int main()
{
    int i;
    int a[LEN] = {2, 4, 6, 8, 10, 12, 14, 16, 18, 20};
    int b[LEN] = {1, 2, 3, 4,  5,  6,  7,  8,  9, 10};
    int c[LEN] = {1, 2, 3, 4,  5,  6,  7,  8,  9, 10};

    /* baseline: pure C */
    int out_c[LEN];
    for (i = 0; i < LEN; i++) {
        out_c[i] = (a[i] + b[i] + c[i]) >> 1;
    }

    /* TIE version using ADD3_DIV2 */
    int out_tie[LEN];
    for (i = 0; i < LEN; i++) {
        out_tie[i] = a[i];
        ADD3_DIV2(out_tie[i], b[i], c[i]);
    }

    /* verify and print */
    int errors = 0;
    for (i = 0; i < LEN; i++) {
        if (out_c[i] != out_tie[i]) errors++;
        printf("C: %d  TIE: %d\n", out_c[i], out_tie[i]);
    }

    if (errors == 0) printf("No errors!\n");
    else printf("%d errors!\n", errors);

    return 0;
}
