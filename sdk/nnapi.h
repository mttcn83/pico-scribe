// Called only inside one serialized utterance. A plan covers one matrix shape
// across all encoder layers. Weights are inputs, never embedded in the graph.
static int ps_offload;

#if defined(__ANDROID__)
#ifndef PS_ANDROID_NN
#define PS_ANDROID_NN 1
// Ask the NDK for function types even when targeting API 21. No direct
// calls to these newer APIs are emitted. ps_nn_available checks them first.
#define NN_COMPATIBILITY_LIBRARY_BUILD
#include <android/NeuralNetworks.h>
#undef NN_COMPATIBILITY_LIBRARY_BUILD
#include <stdlib.h>
#endif
#include <android/api-level.h>
#include <dlfcn.h>

// A direct libneuralnetworks dependency prevents loading the JNI library on
// older phones. Resolve the complete API as one unit, using the NDK types.
// All access is serialized by the same lock as recognition.
#define PS_NN_FUNCTIONS(X) \
    X(_getDeviceCount) X(_getDevice) X(Device_getType) \
    X(Model_create) X(Model_addOperand) X(Model_setOperandValue) \
    X(Model_addOperation) X(Model_identifyInputsAndOutputs) X(Model_finish) \
    X(Model_getSupportedOperationsForDevices) X(Model_free) \
    X(Compilation_createForDevices) X(Compilation_finish) X(Compilation_free) \
    X(Execution_create) X(Execution_setInput) X(Execution_setOutput) \
    X(Execution_compute) X(Execution_free)

#define PS_NN_DECLARE(fn) __typeof__(&ANeuralNetworks##fn) fn;
static struct {
    void *library;
    int checked;
    PS_NN_FUNCTIONS(PS_NN_DECLARE)
} ps_nn;
#undef PS_NN_DECLARE

static int ps_nn_available(void) {
    if (ps_nn.checked) return ps_nn.library != NULL;
    ps_nn.checked = 1;
    if (android_get_device_api_level() < 29) return 0;
    void *library = dlopen("libneuralnetworks.so", RTLD_NOW | RTLD_LOCAL);
    if (!library) return 0;
#define PS_NN_LOAD(fn) \
    ps_nn.fn = (__typeof__(ps_nn.fn))dlsym(library, "ANeuralNetworks" #fn); \
    if (!ps_nn.fn) { dlclose(library); return 0; }
    PS_NN_FUNCTIONS(PS_NN_LOAD)
#undef PS_NN_LOAD
    ps_nn.library = library;
    return 1;
}
#undef PS_NN_FUNCTIONS

__attribute__((destructor)) static void ps_nn_close(void) {
    if (ps_nn.library) dlclose(ps_nn.library);
}
#define PS_NN(fn) ps_nn.fn
#elif defined(PS_ANDROID_NN)
// Directly linked test implementations.
#define PS_NN(fn) ANeuralNetworks##fn
#define ps_nn_available() 1
#endif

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
    if (plan->compiled) PS_NN(Compilation_free)(plan->compiled);
    if (plan->model) PS_NN(Model_free)(plan->model);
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
    if (PS_NN(Model_create)(&plan->model)) return false;
    ANeuralNetworksModel *model = plan->model;
    for (int i = 0; i < 5; i++)
        if (PS_NN(Model_addOperand)(model, &operands[i])) return false;
    return !PS_NN(Model_setOperandValue)(model, 3, &activation, sizeof(activation)) &&
           !PS_NN(Model_addOperation)(model, ANEURALNETWORKS_FULLY_CONNECTED,
                                              4, inputs, 1, outputs) &&
           !PS_NN(Model_identifyInputsAndOutputs)(model, 3, inputs, 1, outputs) &&
           !PS_NN(Model_finish)(model) &&
           !PS_NN(Model_getSupportedOperationsForDevices)(model, &device, 1, &supported) &&
           supported &&
           !PS_NN(Compilation_createForDevices)(model, &device, 1, &plan->compiled) &&
           !PS_NN(Compilation_finish)(plan->compiled);
}

static bool ps_next_device(PsPlan *plan, int rows, int in, int out) {
    uint32_t devices = 0;
    if (PS_NN(_getDeviceCount)(&devices)) return false;
    // Try explicitly enumerated accelerators first, then GPUs. Never use
    // NNAPI's reference CPU, which would add copies to the local SIMD path.
    for (; plan->device_class < 2; plan->device_class++, plan->next = 0) {
        int32_t target = plan->device_class ? ANEURALNETWORKS_DEVICE_GPU
                                            : ANEURALNETWORKS_DEVICE_ACCELERATOR;
        while (plan->next < devices) {
            ANeuralNetworksDevice *device = NULL;
            int32_t type;
            if (PS_NN(_getDevice)(plan->next++, &device) ||
                PS_NN(Device_getType)(device, &type) || type != target) continue;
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
    if (PS_NN(Execution_create)(plan->compiled, &exec)) return false;
    bool ok = !PS_NN(Execution_setInput)(exec, 0, NULL, src, rows * in * sizeof(float)) &&
              !PS_NN(Execution_setInput)(exec, 1, NULL, ps_staging, in * out * sizeof(float)) &&
              !PS_NN(Execution_setInput)(exec, 2, NULL, offsets, out * sizeof(float)) &&
              !PS_NN(Execution_setOutput)(exec, 0, NULL, dst, rows * out * sizeof(float)) &&
              !PS_NN(Execution_compute)(exec);
    PS_NN(Execution_free)(exec);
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
    if (bias && ps_nn_available() && ((in == 768 && out == 2304) || (in == 2304 && out == 768))) {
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
