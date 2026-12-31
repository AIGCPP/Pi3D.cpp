/* Read the installed library's generation defaults without a model or GPU. */
#include <pi3d/pi3d.h>

#include <inttypes.h>
#include <stdio.h>

int main(void) {
    const int32_t abi = pi3d_abi_version();
    printf("Pi3D %s (ABI %" PRId32 ")\n", pi3d_version(), abi);
    if (abi != PI3D_ABI_VERSION) {
        fprintf(stderr, "Expected header ABI %d\n", PI3D_ABI_VERSION);
        return 1;
    }

    pi3d_gen_params params;
    pi3d_status status = pi3d_gen_params_init(&params, sizeof params);
    if (status != PI3D_OK) {
        fprintf(stderr, "%s: %s\n", pi3d_status_string(status), pi3d_last_error_message());
        return 1;
    }
    printf("Defaults: resolution %" PRIu32 ", texture %" PRIu32 ", target faces %" PRIu32 "\n",
           params.resolution, params.texture, params.faces);
    return 0;
}
