/* Run without arguments to probe the installed library, or supply a model and image to reconstruct. */
#include <pi3d/pi3d.h>

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static int fail(pi3d_status status) {
    fprintf(stderr, "%s: %s\n", pi3d_status_string(status), pi3d_last_error_message());
    return 1;
}

static int32_t progress(const pi3d_progress* p, void* user) {
    (void)user;
    fprintf(stderr, "%5.1f%% %s\n", p->fraction * 100, p->phase);
    return 0;
}

int main(int argc, char** argv) {
    if (pi3d_abi_version() != PI3D_ABI_VERSION) {
        fprintf(stderr, "Library ABI %d, expected %d\n", (int)pi3d_abi_version(), PI3D_ABI_VERSION);
        return 1;
    }
    if (argc == 1 || (argc == 2 && strcmp(argv[1], "--version") == 0)) {
        printf("Pi3D %s (ABI %d)\n", pi3d_version(), (int)pi3d_abi_version());
        if (argc == 2) return 0;
        pi3d_device_info device = {.struct_size = sizeof device};
        pi3d_status status = pi3d_probe_device(0, &device);
        if (status == PI3D_ERR_CUDA && device.device_count == 0) {
            printf("No CUDA device: %s\n", pi3d_last_error_message());
            return 0;
        }
        if (status != PI3D_OK) return fail(status);
        printf("%s: %" PRIu64 " bytes free of %" PRIu64 "\n", device.name, device.free_bytes,
               device.total_bytes);
        return 0;
    }
    if (argc != 5) {
        fprintf(stderr, "Usage: %s [--version | trellis|pixal MODELS_DIR IMAGE OUTPUT.glb]\n", argv[0]);
        return 2;
    }

    pi3d_engine_params config;
    pi3d_gen_params request;
    pi3d_status status = pi3d_engine_params_init(&config, sizeof config);
    if (status != PI3D_OK) return fail(status);
    status = pi3d_gen_params_init(&request, sizeof request);
    if (status != PI3D_OK) return fail(status);
    config.family = argv[1];
    config.model = argv[2];
    request.image = argv[3];
    request.output = argv[4];
    request.progress = progress;

    pi3d_engine* engine = NULL;
    pi3d_result* result = NULL;
    status = pi3d_engine_create(&config, &engine);
    if (status != PI3D_OK) return fail(status);
    status = pi3d_generate(engine, &request, &result);
    pi3d_engine_free(engine);
    /* The report belongs to the result, not the engine. */
    if (status == PI3D_OK)
        puts(pi3d_result_report_json(result));
    else
        fail(status);
    pi3d_result_free(result);
    return status == PI3D_OK ? 0 : 1;
}
