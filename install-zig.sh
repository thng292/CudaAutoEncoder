#!/bin/bash

# Define the desired Zig version (e.g., zig-linux-x86_64-0.13.0)
VERSION="0.15.2"
NAME="zig-x86_64-linux-$VERSION"

# Download the Zig archive
# https://ziglang.org/download/0.15.2/zig-x86_64-linux-0.15.2.tar.xz
wget "https://ziglang.org/download/$VERSION/$NAME.tar.xz" -O "/tmp/$VERSION.tar.xz"

# Extract the archive
tar -xf "/tmp/$VERSION.tar.xz" -C "$HOME/"

# Clean up the downloaded archive
rm "/tmp/$VERSION.tar.xz"

# Add Zig to the PATH (for the current session and persistent for future sessions)
echo "export PATH=\"$HOME/$NAME:$PATH\"" >> ~/.bashrc # For Bash
# echo "export PATH=\"$HOME/$VERSION:$PATH\"" >> ~/.zshrc # For Zsh (if applicable)

echo "Zig installation complete. Please restart your shell or run 'source ~/.bashrc' (or ~/.zshrc) to update your PATH."
echo "If you can't, try running zig with it absolute path: $HOME/$NAME/zig"
