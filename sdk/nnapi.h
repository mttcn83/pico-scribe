// Called only inside one serialized utterance. A plan covers one matrix shape
// across all encoder layers. Weights are inputs, never embedded in the graph.
static int ps_offload;

#ifndef PS_ANDROID_NN
#define ps_project linear
static void ps_release_plans(void) {}
#else

typedef struct {
    ANeuralNetworksModel *model;
    ANeuralNetworksCompilation *compiled;
    uint32_t next;
    int device_class;
} PsPlan;

static PsPlan ps_plans[2];
static float *ps_staging;

static void ps_drop(PsPlan *plan) {
    if (plan->compiled) ANeuralNetworksCompilation_free(plan->compiled);
    if (plan->model) ANeuralNetworksModel_free(plan->model);
    plan->compiled = NULL;
    plan->model = NULL;
}

static void ps_release_plans(void) {
    for (int i = 0; i < 2; i++) {
        ps_drop(&ps_plans[i]);
        ps_plans[i] = (PsPlan){0};
    }
    free(ps_staging);
    ps_staging = NULL;
}

static bool ps_compile(PsPlan *plan, const ANeuralNetworksDevice *device,
                       uint32_t rows, uint32_t in, uint32_t out) {
    const uint32_t input[] = {rows, in}, matrix[] = {out, in}, output_dims[] = {rows, out};
    const ANeuralNetworksOperandType operands[] = {
        {ANEURALNETWORKS_TENSOR_FLOAT32, 2, input, 0, 0},
        {ANEURALNETWORKS_TENSOR_FLOAT32, 2, matrix, 0, 0},
        {ANEURALNETWORKS_TENSOR_FLOAT32, 1, &out, 0, 0},
        {ANEURALNETWORKS_INT32, 0, NULL, 0, 0},
        {ANEURALNETWORKS_TENSOR_FLOAT32, 2, output_dims, 0, 0},
    };
    const uint32_t inputs[] = {0, 1, 2, 3}, outputs[] = {4};
    const int32_t activation = ANEURALNETWORKS_FUSED_NONE;
    bool supported = false;
    if (ANeuralNetworksModel_create(&plan->model)) return false;
    ANeuralNetworksModel *model = plan->model;
    for (int i = 0; i < 5; i++)
        if (ANeuralNetworksModel_addOperand(model, &operands[i])) return false;
    return !ANeuralNetworksModel_setOperandValue(model, 3, &activation, sizeof(activation)) &&
           !ANeuralNetworksModel_addOperation(model, ANEURALNETWORKS_FULLY_CONNECTED,
                                              4, inputs, 1, outputs) &&
           !ANeuralNetworksModel_identifyInputsAndOutputs(model, 3, inputs, 1, outputs) &&
           !ANeuralNetworksModel_finish(model) &&
           !ANeuralNetworksModel_getSupportedOperationsForDevices(model, &device, 1, &supported) &&
           supported &&
           !ANeuralNetworksCompilation_createForDevices(model, &device, 1, &plan->compiled) &&
           !ANeuralNetworksCompilation_finish(plan->compiled);
}

static bool ps_next_device(PsPlan *plan, int rows, int in, int out) {
    uint32_t devices = 0;
    if (ANeuralNetworks_getDeviceCount(&devices)) return false;
    // Try explicitly enumerated accelerators first, then GPUs. Never use
    // NNAPI's reference CPU, which would add copies to the local SIMD path.
    for (; plan->device_class < 2; plan->device_class++, plan->next = 0) {
        int32_t target = plan->device_class ? ANEURALNETWORKS_DEVICE_GPU
                                            : ANEURALNETWORKS_DEVICE_ACCELERATOR;
        while (plan->next < devices) {
            ANeuralNetworksDevice *device = NULL;
            int32_t type;
            if (ANeuralNetworks_getDevice(plan->next++, &device) ||
                ANeuralNetworksDevice_getType(device, &type) || type != target) continue;
            if (ps_compile(plan, device, rows, in, out)) return true;
            ps_drop(plan);
        }
    }
    return false;
}

static bool ps_execute(PsPlan *plan, int rows, int in, int out, const float *src,
                       float *dst, const W *weights, const W *bias) {
    if (!ps_staging) ps_staging = malloc((768 * 2304 + 2304) * sizeof(float));
    if (!ps_staging) return false;
    float *offsets = ps_staging + in * out;
    for (int i = 0; i < in * out; i++) ps_staging[i] = f(weights[i]);
    for (int j = 0; j < out; j++) offsets[j] = f(bias[j]);

    ANeuralNetworksExecution *exec = NULL;
    if (ANeuralNetworksExecution_create(plan->compiled, &exec)) return false;
    bool ok = !ANeuralNetworksExecution_setInput(exec, 0, NULL, src, rows * in * sizeof(float)) &&
              !ANeuralNetworksExecution_setInput(exec, 1, NULL, ps_staging, in * out * sizeof(float)) &&
              !ANeuralNetworksExecution_setInput(exec, 2, NULL, offsets, out * sizeof(float)) &&
              !ANeuralNetworksExecution_setOutput(exec, 0, NULL, dst, rows * out * sizeof(float)) &&
              !ANeuralNetworksExecution_compute(exec);
    ANeuralNetworksExecution_free(exec);
    if (!ok) return false;
    for (int i = 0; i < rows * out; i++)
        if (!isfinite(dst[i])) return false;
    // Catch broken or unexpectedly low-precision drivers before propagating a layer.
    for (int j = 0; j < 3; j++) {
        int r = j * (rows - 1) / 2, c = j * (out - 1) / 2;
        float ref = offsets[c] + dot(src + r * in, ps_staging + c * in, in);
        if (fabsf(dst[r * out + c] - ref) > 0.001f * (1 + fabsf(ref))) return false;
    }
    return true;
}

static void ps_project(int rows, int in, int out, float *src, float *dst, W *weights, W *bias) {
    if (bias && ((in == 768 && out == 2304) || (in == 2304 && out == 768))) {
        PsPlan *plan = &ps_plans[in == 2304];
        while (plan->compiled || (plan->device_class < 2 && ps_next_device(plan, rows, in, out))) {
            if (ps_execute(plan, rows, in, out, src, dst, weights, bias)) {
                ps_offload |= plan->device_class ? PICO_SCRIBE_GPU : PICO_SCRIBE_ACCELERATOR;
                return;
            }
            ps_drop(plan);
        }
    }
    linear(rows, in, out, src, dst, weights, bias);
}
#endif
