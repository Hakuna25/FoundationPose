# Conda Environment Version
# SAM2

The code requires `python>=3.10`, as well as `torch>=2.5.1` and `torchvision>=0.20.1`.
```bash
git clone https://github.com/facebookresearch/sam2.git && cd sam2

## create conda environment
conda create -n sam2 python=3.10

## activate conda environment
conda activate sam2

## torch installation
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

pip install -e .
```

To use the SAM 2 predictor and run the example notebooks, `jupyter` and `matplotlib` are required and can be installed by:

```bash
pip install -e ".[notebooks]"
```


# FoundationPose
```bash
# create conda environment
conda create -n foundationpose python=3.9

# activate conda environment
conda activate foundationpose

# Install Eigen3 3.4.0 under conda environment
conda install conda-forge::eigen=3.4.0
export CMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH:/eigen/path/under/conda"

# install dependencies
python -m pip install -r requirements.txt

# Install NVDiffRast
python -m pip install --quiet --no-cache-dir git+https://github.com/NVlabs/nvdiffrast.git

# Kaolin (Optional, needed if running model-free setup)
python -m pip install --quiet --no-cache-dir kaolin==0.15.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.0.0_cu118.html

# PyTorch3D
python -m pip install --quiet --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py39_cu118_pyt200/download.html

# Build extensions
CMAKE_PREFIX_PATH=$CONDA_PREFIX/lib/python3.9/site-packages/pybind11/share/cmake/pybind11 bash build_all_conda.sh
```

# Colmap Handeye
First, follow the [COLMAP installation guide](https://colmap.github.io/). Then, install the required dependencies with the following commands:

```bash
micromamba create -n colmap_calibration python=3.10 -c conda-forge
# For calibration
pip install opencv-python opencv-contrib-python==4.6.0.66 matplotlib open3d colmap-wrapper numpy==1.24.4 pycolmap==0.4.0 ipykernel 
# For data collection (ensure panda-python version matches your arm)
pip install pyrealsense2 panda-python # the version of panda-python: 0.7.4+libfranka.0.10.0
```

# Franka
```bash
## create conda environment
conda create -n franka python=3.8

## activate conda environment
conda activate franka

pip install panda-python # 0.7.5+libfranka.0.10.0
```
