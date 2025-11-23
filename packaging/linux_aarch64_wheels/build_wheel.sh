#!/bin/bash
# Build script for PyTorch3D wheel on aarch64 with Blackwell GB10 GPU support
# Target: Python 3.12, CUDA 13.0, PyTorch 2.9.0
# Uses mounted volumes for iterative development

set -e  # Exit on error

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Configuration
DOCKER_IMAGE_NAME="pytorch3d-blackwell-buildenv"
DOCKER_TAG="py312-cu130-pt290-aarch64"

# Detect script location and set paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKERFILE="${SCRIPT_DIR}/Dockerfile.aarch64-blackwell"

# Find pytorch3d root (look for setup.py)
if [ -f "${SCRIPT_DIR}/../../setup.py" ]; then
    # Running from packaging/linux_aarch64_wheels
    PYTORCH3D_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
elif [ -f "${SCRIPT_DIR}/setup.py" ]; then
    # Running from pytorch3d root (legacy)
    PYTORCH3D_ROOT="${SCRIPT_DIR}"
else
    echo "Error: Cannot find pytorch3d root directory (setup.py not found)"
    exit 1
fi

BUILD_DIR="${PYTORCH3D_ROOT}"
OUTPUT_DIR="${BUILD_DIR}/dist"

# Parse command line arguments
CLEAN_BUILD=false
SHELL_ONLY=false
REBUILD_IMAGE=false
CUSTOM_JOBS=""

print_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -c, --clean          Clean build (remove build artifacts first)"
    echo "  -s, --shell          Open interactive shell in build container"
    echo "  -r, --rebuild-image  Rebuild Docker image"
    echo "  -j, --jobs NUM       Set MAX_JOBS for parallel compilation (default: 8)"
    echo "  -h, --help           Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0                   # Normal build"
    echo "  $0 --clean           # Clean build"
    echo "  $0 --shell           # Open shell for manual debugging"
    echo "  $0 -j 4              # Build with 4 parallel jobs"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--clean)
            CLEAN_BUILD=true
            shift
            ;;
        -s|--shell)
            SHELL_ONLY=true
            shift
            ;;
        -r|--rebuild-image)
            REBUILD_IMAGE=true
            shift
            ;;
        -j|--jobs)
            CUSTOM_JOBS="$2"
            shift 2
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            print_usage
            exit 1
            ;;
    esac
done

# Print colored message
print_msg() {
    local color=$1
    local message=$2
    echo -e "${color}${message}${NC}"
}

# Check if running on aarch64
ARCH=$(uname -m)
if [ "$ARCH" != "aarch64" ] && [ "$ARCH" != "arm64" ]; then
    print_msg "$YELLOW" "Warning: Current architecture is $ARCH, not aarch64/arm64"
    print_msg "$YELLOW" "This build is intended for aarch64 systems"
fi

# Check if Dockerfile exists
if [ ! -f "$DOCKERFILE" ]; then
    print_msg "$RED" "Error: $DOCKERFILE not found"
    exit 1
fi

# Check if setup.py exists
if [ ! -f "${BUILD_DIR}/setup.py" ]; then
    print_msg "$RED" "Error: setup.py not found at ${BUILD_DIR}"
    exit 1
fi

print_msg "$BLUE" "======================================"
print_msg "$BLUE" "PyTorch3D Wheel Builder for aarch64"
print_msg "$BLUE" "======================================"
echo ""
print_msg "$GREEN" "Configuration:"
echo "  - Architecture: aarch64 (ARM64)"
echo "  - Python: 3.12"
echo "  - CUDA: 13.0"
echo "  - PyTorch: 2.9.0"
echo "  - GPU: Blackwell GB10 (sm_120)"
echo "  - Docker Image: $DOCKER_IMAGE_NAME:$DOCKER_TAG"
echo "  - Source Directory: $BUILD_DIR (mounted)"
echo "  - Output Directory: $OUTPUT_DIR (mounted)"
if [ -n "$CUSTOM_JOBS" ]; then
    echo "  - MAX_JOBS: $CUSTOM_JOBS"
fi
echo ""

# Check if image exists or needs rebuild
IMAGE_EXISTS=$(docker images -q "$DOCKER_IMAGE_NAME:$DOCKER_TAG" 2> /dev/null)

if [ -z "$IMAGE_EXISTS" ] || [ "$REBUILD_IMAGE" = true ]; then
    print_msg "$YELLOW" "[1/3] Building Docker image..."
    if [ "$REBUILD_IMAGE" = true ]; then
        print_msg "$CYAN" "Rebuilding image (--rebuild-image specified)"
    else
        print_msg "$CYAN" "Image not found, building for the first time"
    fi

    docker build \
        -f "$DOCKERFILE" \
        -t "$DOCKER_IMAGE_NAME:$DOCKER_TAG" \
        "$BUILD_DIR"

    if [ $? -ne 0 ]; then
        print_msg "$RED" "Error: Docker build failed"
        exit 1
    fi

    print_msg "$GREEN" "Docker image built successfully!"
    echo ""
else
    print_msg "$CYAN" "[1/3] Using existing Docker image (use --rebuild-image to rebuild)"
    echo ""
fi

# Prepare Docker run command with mounted volumes
# Use -i for shell mode, --rm only for build mode
if [ "$SHELL_ONLY" = true ]; then
    DOCKER_RUN_CMD="docker run --rm -it \
        -v ${BUILD_DIR}:/workspace/pytorch3d \
        -v ${OUTPUT_DIR}:/workspace/pytorch3d/dist"
else
    DOCKER_RUN_CMD="docker run --rm \
        -v ${BUILD_DIR}:/workspace/pytorch3d \
        -v ${OUTPUT_DIR}:/workspace/pytorch3d/dist"
fi

# Add custom MAX_JOBS if specified
if [ -n "$CUSTOM_JOBS" ]; then
    DOCKER_RUN_CMD="$DOCKER_RUN_CMD -e MAX_JOBS=$CUSTOM_JOBS"
fi

DOCKER_RUN_CMD="$DOCKER_RUN_CMD $DOCKER_IMAGE_NAME:$DOCKER_TAG"

# Shell-only mode: open interactive shell
if [ "$SHELL_ONLY" = true ]; then
    print_msg "$YELLOW" "[2/3] Opening interactive shell in build container..."
    print_msg "$CYAN" "Source code mounted at: /workspace/pytorch3d"
    print_msg "$CYAN" "Build output will be in: ./dist/"
    echo ""
    print_msg "$GREEN" "Available commands:"
    echo "  python3 setup.py clean           # Clean build artifacts"
    echo "  python3 setup.py bdist_wheel     # Build wheel"
    echo "  ls -lh dist/                     # List built wheels"
    echo ""

    $DOCKER_RUN_CMD bash
    exit 0
fi

# Normal build mode
print_msg "$YELLOW" "[2/3] Running build in container..."

# Clean build if requested
if [ "$CLEAN_BUILD" = true ]; then
    print_msg "$CYAN" "Cleaning previous build artifacts..."
    $DOCKER_RUN_CMD bash -c "python3 setup.py clean || true"

    if [ $? -ne 0 ]; then
        print_msg "$RED" "Warning: Clean command failed, continuing anyway..."
    fi
fi

# Build the wheel
print_msg "$CYAN" "Building PyTorch3D wheel..."
$DOCKER_RUN_CMD bash -c "python3 setup.py bdist_wheel"

if [ $? -ne 0 ]; then
    print_msg "$RED" "Error: Wheel build failed"
    print_msg "$YELLOW" ""
    print_msg "$YELLOW" "Troubleshooting tips:"
    echo "  1. Run with --shell to debug interactively"
    echo "  2. Try --clean for a clean build"
    echo "  3. Reduce parallelism with --jobs 4 (or lower)"
    echo "  4. Check ${OUTPUT_DIR}/build.log for details"
    exit 1
fi

print_msg "$GREEN" "Build completed successfully!"
echo ""

# Display wheel information
print_msg "$YELLOW" "[3/3] Wheel information:"
echo ""

if [ -f "$OUTPUT_DIR"/*.whl ]; then
    ls -lh "$OUTPUT_DIR"/*.whl

    WHEEL_FILE=$(ls "$OUTPUT_DIR"/*.whl | head -n 1)
    WHEEL_NAME=$(basename "$WHEEL_FILE")

    echo ""
    print_msg "$GREEN" "======================================"
    print_msg "$GREEN" "Build completed successfully!"
    print_msg "$GREEN" "======================================"
    echo ""
    print_msg "$BLUE" "Wheel location: $OUTPUT_DIR/$WHEEL_NAME"
    echo ""
    print_msg "$YELLOW" "Installation instructions:"
    echo "  pip install $OUTPUT_DIR/$WHEEL_NAME"
    echo ""
    print_msg "$YELLOW" "To verify installation:"
    echo "  python3 -c 'import pytorch3d; print(pytorch3d.__version__)'"
    echo "  python3 -c 'from pytorch3d import _C; print(\"CUDA extension loaded successfully\")'"
    echo ""

    # Show build artifacts info
    if [ -d "build" ]; then
        BUILD_SIZE=$(du -sh build 2>/dev/null | cut -f1)
        print_msg "$CYAN" "Build artifacts: build/ ($BUILD_SIZE) - can be cleaned with 'python3 setup.py clean'"
    fi
else
    print_msg "$RED" "Error: No wheel file found in $OUTPUT_DIR"
    exit 1
fi

print_msg "$GREEN" "Done!"
echo ""
print_msg "$CYAN" "Useful commands:"
echo "  ./build_wheel.sh --clean          # Clean rebuild"
echo "  ./build_wheel.sh --shell          # Debug interactively"
echo "  ./build_wheel.sh --jobs 4         # Build with 4 parallel jobs"
echo "  ./build_wheel.sh --rebuild-image  # Rebuild Docker image"
