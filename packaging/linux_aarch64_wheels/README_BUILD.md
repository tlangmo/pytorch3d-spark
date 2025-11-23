# Building PyTorch3D for aarch64 with Blackwell GB10 GPU

This guide provides instructions for building PyTorch3D Python wheels on aarch64 (ARM64) architecture with NVIDIA Blackwell GB10 (DGX Spark) GPU support.

## Target Configuration

| Component | Version/Type |
|-----------|-------------|
| Architecture | aarch64 (ARM64) |
| Python | 3.12 |
| CUDA | 13.0.1 |
| PyTorch | 2.9.1+cu130 |
| GPU | NVIDIA Blackwell GB10 (compute capability 12.0) |
| Base Container | nvcr.io/nvidia/cuda:13.0.1-devel-ubuntu24.04 |

## Prerequisites

### System Requirements

1. **Operating System**: Linux aarch64 (ARM64)
2. **Docker**: Docker Engine installed and configured
3. **GPU**: NVIDIA Blackwell GB10 or compatible GPU
4. **NVIDIA Container Toolkit**: For GPU access in containers (optional for build, required for testing)
5. **Disk Space**: At least 10GB free for build process

### Software Requirements

- Docker Engine 20.10+
- bash shell
- Git (to clone the repository)

## Build System Architecture

This build system uses a **mounted volume approach** for iterative development:

- **Docker image**: Contains only the build environment (Python, CUDA, PyTorch, tools)
- **Source code**: Mounted from your host filesystem into the container
- **Build artifacts**: Persist on your host filesystem between builds

### Why This Approach?

1. **Fast Iteration**: Source changes don't require rebuilding the Docker image
2. **Easy Debugging**: Use `--shell` to inspect and fix build failures interactively
3. **Persistent Builds**: Partial builds are preserved, speeding up subsequent attempts
4. **No Data Loss**: Build artifacts remain on your system even if container is removed

## Quick Start

### Using the Build Script (Recommended)

The simplest way to build the wheel:

```bash
# From the pytorch3d root directory
cd packaging/linux_aarch64_wheels
./build_wheel.sh
```

This script will:
1. Build the Docker image with build environment (only needed once)
2. Mount your source code into the container
3. Compile PyTorch3D with Blackwell GPU support
4. Output wheel to `../../dist/` directory

**Advantages of this approach:**
- Source code changes don't require rebuilding the Docker image
- Build artifacts persist between runs for faster iteration
- Easy to debug with `--shell` option
- Can inspect and fix build failures without starting over

### Common Usage Examples

```bash
# Normal build
./build_wheel.sh

# Clean build (remove previous artifacts)
./build_wheel.sh --clean

# Open interactive shell for debugging
./build_wheel.sh --shell

# Build with reduced parallelism (if running out of memory)
./build_wheel.sh --jobs 4

# Rebuild the Docker image (after changing dependencies)
./build_wheel.sh --rebuild-image
```

### Manual Docker Build

If you prefer manual control:

```bash
# From packaging/linux_aarch64_wheels directory

# Build the Docker image (only needed once)
docker build -f Dockerfile.aarch64-blackwell \
    -t pytorch3d-blackwell-buildenv:latest \
    ../../

# Run build with mounted source
docker run --rm -it \
    -v $(pwd)/../../:/workspace/pytorch3d \
    pytorch3d-blackwell-buildenv:latest \
    bash -c "python3 setup.py bdist_wheel"

# Check the wheel
ls -lh ../../dist/*.whl
```

## Build Configuration Details

### GPU Architecture Support

The build includes support for multiple NVIDIA GPU architectures:

| Architecture | Compute Capability | GPU Examples |
|--------------|-------------------|--------------|
| Ampere | 8.0 (sm_80) | A100 |
| Ampere | 8.6 (sm_86) | RTX 3080, RTX 3090 |
| Ada Lovelace | 8.9 (sm_89) | RTX 4090, L40 |
| Hopper | 9.0 (sm_90) | H100 |
| **Blackwell** | **10.0 (sm_100)** | **GB100, GB10** (primary target) |

### Environment Variables

The Dockerfile sets these critical environment variables:

- `FORCE_CUDA=1` - Forces CUDA build
- `CUDA_HOME=/usr/local/cuda` - CUDA toolkit location
- `MAX_JOBS=8` - Parallel compilation jobs
- `TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0"` - Target GPU architectures

### Customizing the Build

#### Change Target GPU Architectures

Edit `Dockerfile.aarch64-blackwell` and modify:

```dockerfile
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0"
```

For example, to build only for Blackwell (fastest compilation):
```dockerfile
ENV TORCH_CUDA_ARCH_LIST="10.0"
```

#### Adjust Compilation Parallelism

If you encounter memory issues during compilation, reduce `MAX_JOBS`:

```dockerfile
ENV MAX_JOBS=4  # Or 2 for systems with limited RAM
```

#### Use Different PyTorch Version

Edit the pip install command in the Dockerfile:

```dockerfile
RUN pip3 install --no-cache-dir \
    torch==2.9.1 \
    torchvision \
    --extra-index-url https://download.pytorch.org/whl/cu130
```

## Installation

After building, install the wheel on your target system:

```bash
# Install dependencies first
pip install torch==2.9.0 --extra-index-url https://download.pytorch.org/whl/cu130
pip install iopath numpy

# Install the PyTorch3D wheel (from pytorch3d root directory)
pip install dist/pytorch3d-*.whl
```

## Verification

### Basic Import Test

```bash
python3 -c "import pytorch3d; print(f'PyTorch3D version: {pytorch3d.__version__}')"
```

Expected output: `PyTorch3D version: 0.7.8`

### CUDA Extension Test

```bash
python3 -c "from pytorch3d import _C; print('CUDA extensions loaded successfully')"
```

Expected output: `CUDA extensions loaded successfully`

### Functional Test

```python
import torch
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    FoVPerspectiveCameras,
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
)

print("All core imports successful!")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compute capability: {torch.cuda.get_device_capability(0)}")
```

### GPU Functionality Test

```python
import torch
from pytorch3d.ops import ball_query

# Create test data on GPU
points = torch.randn(1, 1000, 3).cuda()
queries = torch.randn(1, 100, 3).cuda()

# Test CUDA operation
result = ball_query(queries, points, K=10, radius=0.5)
print(f"ball_query test passed! Result shape: {result.idx.shape}")
```

## Troubleshooting

### Build Failures

#### Error: "CUDA not available"

**Cause**: CUDA toolkit not found or `FORCE_CUDA` not set

**Solution**: The Dockerfile already sets `FORCE_CUDA=1`. If still failing, check that the base container has CUDA:

```bash
docker run --rm nvcr.io/nvidia/cuda:13.0.1-devel-ubuntu24.04 nvcc --version
```

#### Error: "unsupported GPU architecture 'compute_100'"

**Cause**: Your CUDA toolkit doesn't support compute capability 10.0

**Solution**: Remove sm_100 from `TORCH_CUDA_ARCH_LIST` and build only for your available architectures:

```dockerfile
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
```

#### Error: "Out of memory" during compilation

**Cause**: Insufficient RAM for parallel compilation

**Solution**: Reduce `MAX_JOBS` in the Dockerfile:

```dockerfile
ENV MAX_JOBS=2  # Reduce from 8 to 2
```

#### Error: "CUB_HOME not found"

**Cause**: Missing CUB library (should not happen with CUDA 13.0)

**Solution**: CUB is included in CUDA 13.0 toolkit. This warning can be ignored. If build fails:

```dockerfile
ENV CUB_HOME=/usr/local/cuda/include
```

### Installation Failures

#### Error: "torch not found" when installing wheel

**Cause**: PyTorch not installed or wrong version

**Solution**: Install PyTorch first with exact version:

```bash
pip install torch==2.9.0 --extra-index-url https://download.pytorch.org/whl/cu130
```

#### Error: "ImportError: cannot import name '_C'"

**Cause**: CUDA extensions not built or incompatible PyTorch version

**Solution**:
1. Verify PyTorch CUDA support: `python -c "import torch; print(torch.cuda.is_available())"`
2. Rebuild the wheel ensuring `FORCE_CUDA=1` is set
3. Check PyTorch version matches: `python -c "import torch; print(torch.__version__)"`

### Runtime Issues

#### Warning: "CUDA initialization error"

**Cause**: GPU not accessible or driver mismatch

**Solution**:
1. Check GPU access: `nvidia-smi`
2. Verify CUDA driver compatibility with CUDA 13.0
3. Update NVIDIA drivers if necessary

#### Poor Performance on Blackwell GPU

**Cause**: Wheel built without sm_100 support

**Solution**: Verify build included sm_100:
```bash
# Check wheel was built with correct arch
unzip -p dist/pytorch3d-*.whl pytorch3d/_C*.so | strings | grep -i "sm_"
```

Should include references to `sm_100`.

## Iterative Development Workflow

The mounted volume approach makes it easy to iterate on fixes when builds fail:

### Typical Debug Workflow

```bash
# 1. First build attempt
./build_wheel.sh

# Build fails with error...

# 2. Open interactive shell to investigate
./build_wheel.sh --shell

# Inside container:
# - Inspect build logs
# - Try building manually: python3 setup.py bdist_wheel
# - Identify the issue
# Exit the container

# 3. Fix the issue in your source code (on host)
# Edit files using your favorite editor

# 4. Try again without rebuilding image
./build_wheel.sh

# Still failing? Clean and retry
./build_wheel.sh --clean

# Need to reduce memory usage?
./build_wheel.sh --jobs 2
```

### Interactive Shell Commands

When you run `./build_wheel.sh --shell`, useful commands inside the container:

```bash
# Check environment
python3 --version
nvcc --version
python3 -c "import torch; print(torch.__version__)"

# Manual build with verbose output
python3 setup.py build_ext --inplace -v

# Build just the wheel
python3 setup.py bdist_wheel

# Clean build artifacts
python3 setup.py clean

# Check what's in dist/
ls -lh dist/

# Inspect build directory
ls -lh build/

# Test import without installing wheel
PYTHONPATH=/workspace/pytorch3d python3 -c "import pytorch3d"
```

### Preserving Build Artifacts

Build artifacts in `build/` directory are preserved on your host:

- **First build**: ~20-40 minutes (full compilation)
- **Incremental build**: ~2-5 minutes (only changed files)
- **Clean build**: Back to full compilation time

To manually clean:
```bash
# From pytorch3d root
rm -rf build/ dist/ *.egg-info
```

### Modifying Build Configuration

You can modify environment variables without rebuilding the image:

```bash
# Change parallelism on the fly
./build_wheel.sh --jobs 4

# Or set environment variables for the container
docker run --rm -it \
    -e MAX_JOBS=2 \
    -e TORCH_CUDA_ARCH_LIST="10.0" \
    -v $(pwd)/../../:/workspace/pytorch3d \
    pytorch3d-blackwell-buildenv:latest \
    bash -c "python3 setup.py bdist_wheel"
```

### When to Rebuild the Docker Image

You only need `--rebuild-image` when:

- Changing Python version
- Updating PyTorch version
- Adding system dependencies (apt packages)
- Modifying Dockerfile

Source code changes never require image rebuild!

## Advanced Usage

### Building for Multiple Architectures

To create wheels for different GPU architectures in one build:

```bash
# Modify TORCH_CUDA_ARCH_LIST in Dockerfile
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0"
```

This creates a larger wheel but supports more GPUs.

### Cross-Compilation Notes

This Dockerfile is designed for **native aarch64 builds**, not cross-compilation from x86_64. If you need to cross-compile:

1. Use Docker buildx with `--platform linux/arm64`
2. Set up QEMU for aarch64 emulation
3. Note: Emulated builds are significantly slower (4-10x)

### Continuous Integration

To integrate into CI/CD:

```yaml
# Example GitHub Actions workflow
- name: Build PyTorch3D wheel
  run: |
    cd packaging/linux_aarch64_wheels
    ./build_wheel.sh

- name: Upload wheel
  uses: actions/upload-artifact@v3
  with:
    name: pytorch3d-wheel-aarch64-blackwell
    path: dist/*.whl
```

## Performance Notes

### Compilation Time

- **Full build** (all architectures): 20-40 minutes on 8-core aarch64
- **Single architecture** (sm_100 only): 8-15 minutes
- **Memory usage**: Peak ~8GB during compilation

### Wheel Size

- **All architectures**: ~200-300 MB
- **Single architecture**: ~50-80 MB

## Additional Resources

- [PyTorch3D Documentation](https://pytorch3d.org/)
- [PyTorch3D GitHub](https://github.com/facebookresearch/pytorch3d)
- [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads)
- [PyTorch Installation Guide](https://pytorch.org/get-started/locally/)

## Support and Contributing

### Reporting Issues

If you encounter issues with this build process:

1. Check the troubleshooting section above
2. Verify your system meets the prerequisites
3. Open an issue on the PyTorch3D GitHub repository

### Known Limitations

1. **Untested Configuration**: PyTorch 2.9.0 + CUDA 13.0 + aarch64 is not officially tested by PyTorch3D maintainers
2. **Blackwell Support**: sm_100 support depends on CUDA 13.0 toolkit compatibility
3. **Binary Compatibility**: Wheel built for specific PyTorch version; must match at runtime

## Version History

- **v1.0** (2025-11-23): Initial build configuration for Blackwell GB10 on aarch64

## License

This build configuration is provided as-is. PyTorch3D is licensed under the BSD License.
