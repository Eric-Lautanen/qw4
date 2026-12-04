/* Optional GPU matvec accelerator. Opt-in with QW4_GPU=1; without a driver,
 * or without that variable, the CPU path is untouched. */
#ifndef QW4_GPU_ACCEL_H
#define QW4_GPU_ACCEL_H
void qw4_gpu_accel_init(void);
void qw4_gpu_accel_shutdown(void);
#endif
