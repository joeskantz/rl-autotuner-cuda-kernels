# GPU Setup on Windows with WSL2 + NVIDIA GPU

Follow these steps to configure the GPU/WSL environment. Note, steps may look slightly different depending on exact hardware. We used:

Windows 11, Ubuntu 24.04 via WSL2, NVIDIA GeForce RTX 5070 Ti, CUDA toolkit 13.0, and Nsight Compute (`ncu`) version 2025.3

## 1. Windows Setup
1. Install/update NVIDIA Windows driver (Game Ready or Studio). Do not install a Linux NVIDIA driver inside WSL.
2. Allow access to the GPU's performance counters, needed for `ncu`: NVIDIA Control panel --> Desktop --> Enable Developer Settings --> Developer --> Manage GPU Performance Counters --> **Allow access to all users**
3. In PowerShell (Run as Administrator):
    ```powershell
    wsl --install -d Ubuntu-24.04
    # reboot if prompted
    wsl --update
    wsl -l -v # your distro should show version 2
    ```
4. Launch this wsl distro in powershell:
    ```powershell
    wsl -d Ubuntu-24.04
    ```
    and follow the instructions to create Linux username/password.

## 2. Inside WSL

```bash
# Build tools (nvcc needs g++) and git
sudo apt update && sudo apt install -y build-essential git

# CUDA toolkit from NVIDIA's WSL repo (toolkit only, no driver)
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update && sudo apt install -y cuda-toolkit-13-0 # includes ncu
# Install cuda-toolkit-X-Y, not "cuda" or "cuda-drivers", which pull in a Linux driver

echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

# Python environment manager
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH" # use uv in this shell; new terminals pick it up automatically
```

## 3. Clone this repo into Linux filesystem

Clone from inside WSL under the Linux home directory (`~/`), **not** under `/mnt/c/...` (which specifies a mounted Windows drive). Cloning the repo into Windows filesystem and then opening in WSL will result in a significant slowdown in some places (git, builds, etc.) due to the filesystem I/O boundary.

```bash
mkdir -p ~/dev && cd ~/dev

git clone https://github.com/joeskantz/rl-autotuner-cuda-kernels.git

cd rl-autotuner-cuda-kernels
```

## 4. Verify the GPU, toolkit, and profiler

```bash
nvidia-smi # should list your GPU; "CUDA Version" (or "CUDA UMD Version") must be ≥ the toolkit version
nvcc --version # should match the toolkit you installed

cat > /tmp/t.cu <<'EOF'
#include <cstdio>
__global__ void k(float* x){ x[threadIdx.x] *= 2.f; }
int main(){
  cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
  printf("%s, compute capability %d.%d\n", p.name, p.major, p.minor);
  float* d; cudaMalloc(&d, 1024); k<<<1,256>>>(d); cudaDeviceSynchronize();
  printf("kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
}
EOF
nvcc -arch=native -o /tmp/t /tmp/t.cu && /tmp/t
ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active /tmp/t
```

If everything is working:
- `/tmp/t` prints your GPU's name, its compute capability, and `kernel: no error`.
- `ncu` prints a metric table.

## Troubleshooting

- **`ncu` shows `ERR_NVGPUCTRPERM`:** the counter setting from step 1.2 hasn't taken effect. Run `wsl --shutdown` in PowerShell, reopen WSL, and try again. Driver updates can reset this setting.
- **`nvidia-smi` not found or no GPU listed:** update the Windows driver and run `wsl --update`. Make sure no Linux NVIDIA driver was installed inside WSL.
- **`nvcc` not found:** check that `/usr/local/cuda/bin` is on your `PATH` (`source ~/.bashrc`).
