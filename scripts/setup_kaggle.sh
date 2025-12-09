#!/bin/bash
set -e

echo "Starting setup for Kaggle environment..."

# 1. Install g++-13 (Required for C++20 features like <format>, <ranges>)
echo "Installing g++-13..."
sudo add-apt-repository ppa:ubuntu-toolchain-r/test -y
sudo apt-get update
sudo apt-get install -y g++-13
# Set g++-13 as the default compiler
sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 100 --slave /usr/bin/g++ g++ /usr/bin/g++-13

# 2. Install CUDA 12.6 (Required for C++20 support in nvcc)
echo "Installing CUDA 12.6..."
# Remove old/incompatible version if it exists
sudo apt-get remove -y nvidia-cuda-toolkit || true

# Download and install CUDA 12.6 from NVIDIA developer repo
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
sudo mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/12.6.0/local_installers/cuda-repo-ubuntu2204-12-6-local_12.6.0-560.28.03-1_amd64.deb
sudo dpkg -i cuda-repo-ubuntu2204-12-6-local_12.6.0-560.28.03-1_amd64.deb
sudo cp /var/cuda-repo-ubuntu2204-12-6-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
sudo apt-get -y install cuda-toolkit-12-6

# Clean up installer
rm cuda-repo-ubuntu2204-12-6-local_12.6.0-560.28.03-1_amd64.deb

# 3. Configure Environment Variables
echo "Configuring environment variables..."
# Add to .bashrc for persistence
echo 'export PATH=/usr/local/cuda-12.6/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc

echo "Setup complete!"
echo "Please run: source ~/.bashrc"
echo "Then you can build with: make debug -B -j"
