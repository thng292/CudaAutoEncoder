#! /bin/bash
set -exu

if [ -z "$1" ]; then
  echo "Usage: $0 <path_to_cu_or_cpp_file>"
  exit 1
fi

file_path=$1

if [[ "$file_path" == *.cu ]]; then
  cpp_file="${file_path%.*}.cpp"
  cp "$file_path" "$cpp_file"
  clang++ -c "$cpp_file" -std=c++23 -o tmp.o -fsyntax-only -Isrc/include
  rm "$cpp_file"
elif [[ "$file_path" == *.cpp ]]; then
  clang++ -c "$file_path" -std=c++23 -o tmp.o -fsyntax-only -Isrc/include
else
  echo "Error: Input file must be a .cu or .cpp file"
  exit 1
fi
