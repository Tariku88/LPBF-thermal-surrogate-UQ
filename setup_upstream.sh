#!/bin/bash
# Fetches the network code and the released weights of Tang et al. (2024), which this repository does not copy.
# MIT licence of the original repository: https://github.com/HighTempIntegrity/JianTang-PINNs-CA
set -e
COMMIT=f5c8e4622140200d2f837b467e0fe15222609a36
git clone https://github.com/HighTempIntegrity/JianTang-PINNs-CA.git _tang
git -C _tang checkout -q $COMMIT
mkdir -p upstream released3d pylib/torchvision
cp -r _tang/PINNs_code/ThermoPINNs upstream/ThermoPINNs
cp _tang/network_20230826_082323/model_state.pth released3d/model_state.pth
# Compatibility only, no change to physics, sampling, network, loss or optimiser:
sed -i 's/np\.NAN/np.nan/g' upstream/ThermoPINNs/FitClass.py      # alias removed in NumPy 2
echo "# imported by ThermoPINNs/__init__.py but never used" > pylib/torchvision/__init__.py
rm -rf _tang
echo "md5 of the released weights (expected fb9c072292fb1aabc6f00ce59e8d6be1):"
md5sum released3d/model_state.pth
