import os
torch_lib_path = r"C:\Users\qingf\Documents\sign_git\sign_transformer\itsp\Lib\site-packages\torch\lib"
ipex_bin_path = r"C:\Users\qingf\Documents\sign_git\sign_transformer\itsp\Lib\site-packages\intel_extension_for_pytorch\bin"
oneapi_bin_path = r"C:\Program Files (x86)\Intel\oneAPI\2025.2\bin"
itsp_library_bin_path = r"C:\Users\qingf\Documents\sign_git\sign_transformer\itsp\Library\bin"
# 只需要调用主要的setvars.bat，它会自动设置所有依赖项
os.system('"C:\\Program Files (x86)\\Intel\\oneAPI\\setvars.bat" intel64')
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["INCLUDE"] = f"{os.environ.get('LEVEL_ZERO_V1_SDK_PATH', '')}\\include;{os.environ.get('INCLUDE', '')}"
os.environ["XPU_ENABLE_KINETO"] = "1"
os.add_dll_directory(torch_lib_path)
os.add_dll_directory(ipex_bin_path)
os.add_dll_directory(oneapi_bin_path)
os.add_dll_directory(itsp_library_bin_path)
import torch
print(torch.__version__)
import intel_extension_for_pytorch as ipex



print(ipex.__version__) 
[
    print(f"[{i}]: {torch.xpu.get_device_properties(i)}")
    for i in range(torch.xpu.device_count())
]
