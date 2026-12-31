#define _POSIX_C_SOURCE 200809L
#include <pi3d/pi3d.h>

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ABI 1, as seen by a C compiler with the installed public header. */
#define SIZE(type, bytes) _Static_assert(sizeof(type) == (bytes), #type " size")
#define FIELD(type, field, offset) _Static_assert(offsetof(type, field) == (offset), #type "." #field)
_Static_assert(PI3D_ABI_VERSION == 1 && PI3D_PROTOCOL_VERSION == 2, "public versions");
SIZE(pi3d_status, 4);
SIZE(pi3d_weight, 16);
FIELD(pi3d_weight, name, 0);
FIELD(pi3d_weight, path, 8);
SIZE(pi3d_engine_params, 56);
FIELD(pi3d_engine_params, struct_size, 0);
FIELD(pi3d_engine_params, family, 8);
FIELD(pi3d_engine_params, model, 16);
FIELD(pi3d_engine_params, weights, 24);
FIELD(pi3d_engine_params, weight_count, 32);
FIELD(pi3d_engine_params, vram_budget_bytes, 40);
FIELD(pi3d_engine_params, device, 48);
FIELD(pi3d_engine_params, reserved, 52);
SIZE(pi3d_progress, 40);
FIELD(pi3d_progress, struct_size, 0);
FIELD(pi3d_progress, phase, 8);
FIELD(pi3d_progress, step, 16);
FIELD(pi3d_progress, total_steps, 20);
FIELD(pi3d_progress, fraction, 24);
FIELD(pi3d_progress, elapsed_seconds, 32);
SIZE(pi3d_gen_params, 88);
FIELD(pi3d_gen_params, struct_size, 0);
FIELD(pi3d_gen_params, image, 8);
FIELD(pi3d_gen_params, output, 16);
FIELD(pi3d_gen_params, preview_output, 24);
FIELD(pi3d_gen_params, stages, 32);
FIELD(pi3d_gen_params, reuse, 40);
FIELD(pi3d_gen_params, fill, 48);
FIELD(pi3d_gen_params, seed, 56);
FIELD(pi3d_gen_params, resolution, 60);
FIELD(pi3d_gen_params, texture, 64);
FIELD(pi3d_gen_params, faces, 68);
FIELD(pi3d_gen_params, progress, 72);
FIELD(pi3d_gen_params, user, 80);
SIZE(pi3d_device_info, 296);
FIELD(pi3d_device_info, struct_size, 0);
FIELD(pi3d_device_info, total_bytes, 8);
FIELD(pi3d_device_info, free_bytes, 16);
FIELD(pi3d_device_info, index, 24);
FIELD(pi3d_device_info, device_count, 28);
FIELD(pi3d_device_info, major, 32);
FIELD(pi3d_device_info, minor, 36);
FIELD(pi3d_device_info, name, 40);

/* Keep the calls and their checks in Release builds too. */
#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        if (!(expr)) {                                                                                       \
            fprintf(stderr, "%s:%d: %s failed (last API error: %s)\n", __FILE__, __LINE__, #expr,            \
                    pi3d_last_error_message());                                                              \
            exit(EXIT_FAILURE);                                                                              \
        }                                                                                                    \
    } while (0)

static void versions(void) {
    char version[64];
    snprintf(version, sizeof version, "%d.%d.%d", PI3D_VERSION_MAJOR, PI3D_VERSION_MINOR, PI3D_VERSION_PATCH);
    CHECK(strcmp(pi3d_version(), version) == 0);
    CHECK(pi3d_abi_version() == PI3D_ABI_VERSION);
#define STATUS(name, value)                                                                                  \
    _Static_assert(name == (value), #name);                                                                  \
    CHECK(strcmp(pi3d_status_string(name), #name) == 0)
    STATUS(PI3D_OK, 0);
    STATUS(PI3D_CANCELLED, 1);
    STATUS(PI3D_ERR_INVALID_ARGUMENT, -1);
    STATUS(PI3D_ERR_ABI_MISMATCH, -2);
    STATUS(PI3D_ERR_NOT_SUPPORTED, -3);
    STATUS(PI3D_ERR_BUSY, -4);
    STATUS(PI3D_ERR_OUT_OF_MEMORY, -5);
    STATUS(PI3D_ERR_MODEL, -6);
    STATUS(PI3D_ERR_IO, -7);
    STATUS(PI3D_ERR_CUDA, -8);
    STATUS(PI3D_ERR_INTERNAL, -9);
#undef STATUS
    CHECK(strcmp(pi3d_status_string(INT32_MIN), "PI3D_UNKNOWN_STATUS") == 0);
}

static void invalid_handles(void) {
    pi3d_device_info info = {0};
    CHECK(pi3d_probe_device(0, NULL) == PI3D_ERR_INVALID_ARGUMENT);
    CHECK(pi3d_probe_device(0, &info) == PI3D_ERR_ABI_MISMATCH);
    info.struct_size = sizeof info;
    CHECK(pi3d_probe_device(-1, &info) == PI3D_ERR_INVALID_ARGUMENT);
    CHECK(pi3d_engine_params_init(NULL, sizeof(pi3d_engine_params)) == PI3D_ERR_INVALID_ARGUMENT);
    CHECK(pi3d_gen_params_init(NULL, sizeof(pi3d_gen_params)) == PI3D_ERR_INVALID_ARGUMENT);
    CHECK(pi3d_gen_params_validate(NULL) == PI3D_ERR_INVALID_ARGUMENT);
    pi3d_result* result = NULL;
    CHECK(pi3d_inspect_file(NULL, &result) == PI3D_ERR_INVALID_ARGUMENT);
    CHECK(pi3d_engine_preload(NULL, 1, &result) == PI3D_ERR_INVALID_ARGUMENT);
    CHECK(pi3d_engine_release(NULL, 1, &result) == PI3D_ERR_INVALID_ARGUMENT);
    CHECK(pi3d_generate(NULL, NULL, &result) == PI3D_ERR_INVALID_ARGUMENT);
    CHECK(pi3d_cancel(NULL) == PI3D_ERR_INVALID_ARGUMENT);
    CHECK(pi3d_last_error_message() && *pi3d_last_error_message());
    CHECK(!result && !pi3d_result_report_json(NULL) && pi3d_result_seed(NULL) == 0);
    pi3d_result_free(NULL);
    pi3d_engine_free(NULL);
}

static char directory[PATH_MAX], input[PATH_MAX], output[PATH_MAX];

static void cleanup(void) {
    unlink(input);
    unlink(output);
    rmdir(directory);
}

static void fixture(void) {
    const char* tmp = getenv("TMPDIR");
    int n = snprintf(directory, sizeof directory, "%s/pi3d-abi-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    CHECK(n > 0 && (size_t)n < sizeof directory && mkdtemp(directory));
    CHECK(atexit(cleanup) == 0);
    n = snprintf(input, sizeof input, "%s/fixture.safetensors", directory);
    CHECK(n > 0 && (size_t)n < sizeof input);
    n = snprintf(output, sizeof output, "%s/model.glb", directory);
    CHECK(n > 0 && (size_t)n < sizeof output);
    const char header[] = "{\"x\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    const uint64_t size = sizeof header - 1;
    FILE* file = fopen(input, "wb");
    CHECK(file && fwrite(&size, sizeof size, 1, file) == 1);
    CHECK(fwrite(header, 1, size, file) == size && fputc(0, file) == 0 && fclose(file) == 0);
}

static void parameters(void) {
    pi3d_engine_params config;
    pi3d_gen_params gen;
    memset(&config, 0xa5, sizeof config);
    CHECK(pi3d_engine_params_init(&config, sizeof config - 1) == PI3D_ERR_ABI_MISMATCH);
    CHECK(((unsigned char*)&config)[sizeof config - 1] == 0xa5);
    struct {
        pi3d_gen_params params;
        unsigned char tail[8];
    } future;
    memset(&future, 0xa5, sizeof future);
    CHECK(pi3d_gen_params_init(&future.params, sizeof future) == PI3D_ERR_ABI_MISMATCH);
    CHECK(future.tail[0] == 0xa5);
    CHECK(pi3d_engine_params_init(&config, sizeof config) == PI3D_OK);
    CHECK(pi3d_gen_params_init(&gen, sizeof gen) == PI3D_OK);
    CHECK(config.struct_size == sizeof config && !config.reserved && !config.weight_count);
    CHECK(gen.struct_size == sizeof gen && !gen.progress && !gen.user);
    CHECK(pi3d_gen_params_validate(&gen) == PI3D_ERR_INVALID_ARGUMENT);
    /* Validation checks paths and options, not the image contents or the GPU. */
    gen.image = input;
    gen.output = output;
    gen.seed = UINT32_MAX;
    CHECK(pi3d_gen_params_validate(&gen) == PI3D_OK);
    pi3d_gen_params bad = gen;
    bad.struct_size--;
    CHECK(pi3d_gen_params_validate(&bad) == PI3D_ERR_ABI_MISMATCH);
    pi3d_result* result = NULL;
    CHECK(pi3d_check(&config, &bad, &result) == PI3D_ERR_ABI_MISMATCH);
#define INVALID(field, value)                                                                                \
    do {                                                                                                     \
        bad = gen;                                                                                           \
        bad.field = (value);                                                                                 \
        CHECK(pi3d_gen_params_validate(&bad) == PI3D_ERR_INVALID_ARGUMENT);                                  \
    } while (0)
    INVALID(image, NULL);
    INVALID(output, "");
    INVALID(preview_output, output);
    INVALID(fill, NAN);
    INVALID(fill, 0.49);
    INVALID(fill, 1.01);
    INVALID(resolution, 768);
    INVALID(texture, 512);
    INVALID(faces, 0);
#undef INVALID

    config.family = "trellis";
    config.model = directory;
    pi3d_engine* engine = (void*)&config; /* A failing create must clear the caller's slot. */
    CHECK(pi3d_engine_create(NULL, &engine) == PI3D_ERR_INVALID_ARGUMENT && !engine);
    CHECK(pi3d_engine_create(&config, NULL) == PI3D_ERR_INVALID_ARGUMENT);
    config.struct_size++;
    CHECK(pi3d_engine_create(&config, &engine) == PI3D_ERR_ABI_MISMATCH);
    CHECK(pi3d_check(&config, &gen, &result) == PI3D_ERR_ABI_MISMATCH);
    config.struct_size = sizeof config;
    config.reserved = 1;
    CHECK(pi3d_engine_create(&config, &engine) == PI3D_ERR_INVALID_ARGUMENT);
    config.reserved = 0;
    config.family = "other";
    CHECK(pi3d_engine_create(&config, &engine) == PI3D_ERR_INVALID_ARGUMENT);
    config.family = "trellis";
    config.device = -1;
    CHECK(pi3d_engine_create(&config, &engine) == PI3D_ERR_INVALID_ARGUMENT);
    config.device = 0;
    config.weight_count = 1;
    CHECK(pi3d_engine_create(&config, &engine) == PI3D_ERR_INVALID_ARGUMENT);
    const pi3d_weight weights[] = {{"trellis_2_int8_convrot.safetensors", input},
                                   {"trellis_2_int8_convrot.safetensors", input}};
    config.weights = weights;
    config.weight_count = 2;
    CHECK(pi3d_engine_create(&config, &engine) == PI3D_ERR_INVALID_ARGUMENT && !engine);
    CHECK(!result && access(output, F_OK) == -1);
}

static void ownership(void) {
    pi3d_result* inspected = NULL;
    CHECK(pi3d_inspect_file(input, NULL) == PI3D_ERR_INVALID_ARGUMENT);
    CHECK(pi3d_inspect_file(input, &inspected) == PI3D_OK && inspected);
    const char* report = pi3d_result_report_json(inspected);
    CHECK(report && strstr(report, "fixture.safetensors") && strstr(report, "\"tensors\""));
    char* snapshot = strdup(report);
    CHECK(snapshot);
    pi3d_result* other = inspected;
    CHECK(pi3d_inspect_file(directory, &other) == PI3D_ERR_INVALID_ARGUMENT && !other);
    CHECK(pi3d_inspect_file(output, &other) == PI3D_ERR_IO && !other);
    pi3d_engine_params config;
    pi3d_gen_params gen;
    CHECK(pi3d_engine_params_init(&config, sizeof config) == PI3D_OK);
    CHECK(pi3d_gen_params_init(&gen, sizeof gen) == PI3D_OK);
    config.family = "trellis";
    config.model = directory;
    gen.image = input;
    gen.output = output;
    CHECK(pi3d_check(&config, &gen, &other) == PI3D_OK && other && other != inspected);
    const char* refusal = pi3d_result_report_json(other);
    CHECK(refusal && strstr(refusal, "\"refused_by\"") && strstr(refusal, "\"load\"") &&
          strstr(refusal, "\"error\""));
    pi3d_result_free(other);
    CHECK(strcmp(report, snapshot) == 0 && strcmp(pi3d_result_report_json(inspected), snapshot) == 0);
    CHECK(access(output, F_OK) == -1);
    pi3d_result_free(inspected);
    free(snapshot);
}

int main(void) {
    versions();
    invalid_handles();
    fixture();
    parameters();
    ownership();
    return 0;
}
