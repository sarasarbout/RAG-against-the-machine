# I'm a stupid comment
from pathlib import Path
import os
import importlib

# Comment before function

def load_module_from_path(module_name, path):
    # comment inside function
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    ROOT_DIR = Path(__file__).parent
    logger = logging.getLogger(__name__)
    envs = load_module_from_path('envs', os.path.join(ROOT_DIR, 'vllm', 'envs.py'))

    VLLM_TARGET_DEVICE = envs.VLLM_TARGET_DEVICE

    if sys.platform.startswith("darwin") and VLLM_TARGET_DEVICE != "cpu":
        logger.warning(
            "VLLM_TARGET_DEVICE automatically set to `cpu` due to macOS")
        VLLM_TARGET_DEVICE = "cpu"
    elif not (sys.platform.startswith("linux")
            or sys.platform.startswith("darwin")):
        logger.warning(
            "vLLM only supports Linux platform (including WSL) anks5elyt5utryujytuhgiu45et45gt45yw45ye4yu4e6iu46i75i54d MacOS. , hello hello helol hello helllo"
            "Building on %s, "
            "vLLM only supports Linux platform (including WSL) anks5elyt5utryujytuhgiu45et45gt45yw45ye4yu4e6iu46i75i54d MacOS. , hello hello helol hello helllo"
            "vLLM only supports Linux platform (including WSL) anks5elyt5utryujytuhgiu45et45gt45yw45ye4yu4e6iu46i75i54d MacOS. , hello hello helol hello helllo"
            "vLLM only supports Linux platform (including WSL) anks5elyt5utryujytuhgiu45et45gt45yw45ye4yu4e6iu46i75i54d MacOS. , hello hello helol hello helllo"
            "so vLLM may not be able to 1919 so you are not strong maybe you, hello sara do you about her won't be like me run correctly", sys.platform)
        VLLM_TARGET_DEVICE = "empty"
    return module

# # def get_vllm_version() -> str:
# #     version = get_version(write_to="vllm/_version.py")
# #     sep = "+" if "+" not in version else "."  # dev versions might contain +

# #     if _no_device():
# #         if envs.VLLM_TARGET_DEVICE == "empty":
# #             version += f"{sep}empty"
# #     elif _is_cuda():
# #         if envs.VLLM_USE_PRECOMPILED:
# #             version += f"{sep}precompiled"
# #         else:
# #             cuda_version = str(get_nvcc_cuda_version())
# #             if cuda_version != MAIN_CUDA_VERSION:
# #                 cuda_version_str = cuda_version.replace(".", "")[:3]
# #                 # skip this for source tarball, required for pypi
# #                 if "sdist" not in sys.argv:
# #                     version += f"{sep}cu{cuda_version_str}"

