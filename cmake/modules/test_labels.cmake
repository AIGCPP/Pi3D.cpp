# CI runs only the device-independent set. The synthetic GPU cases skip without a CUDA device.
set_tests_properties(abi example_c sidecar cli weights glb atlas shading preview image cascade child_tiles
  PROPERTIES LABELS cpu ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
set_tests_properties(attention convrot vae_ops vision PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
