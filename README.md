## Installation
```
pip install -r requirements.txt
```

### If using GPU
```
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

#### Install additional packages for GPU on Linux
```bash
pip install -r requirements_linux_gpu.txt
```

#### Add NVIDIA libraries to path on Linux (pyenv)
```bash
export LD_LIBRARY_PATH=$(find $VIRTUAL_ENV/lib/python3.10/site-packages/nvidia -type d -name lib | paste -sd:):$LD_LIBRARY_PATH
```